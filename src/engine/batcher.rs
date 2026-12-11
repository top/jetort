//! Cross-request micro-batching.
//!
//! Requests are queued on a channel. A single worker forms a dispatch from whatever is
//! waiting, bounded by `max_weight` (normally one device batch), and runs up to
//! `concurrency` dispatches at once. With `window == 0` nothing ever waits on a timer:
//! an idle server dispatches immediately, and a busy server batches naturally because
//! requests accumulate while the previous dispatch occupies the device.

use crate::error::AppError;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, oneshot, Semaphore};

#[derive(Debug, Clone, Copy)]
pub struct BatcherConfig {
    /// Upper bound on summed item weight per dispatch. A single oversize job still runs alone.
    pub max_weight: usize,
    /// Optional extra time to wait for companions after the first job. Zero disables.
    pub window: Duration,
    /// Dispatches allowed to execute concurrently.
    pub concurrency: usize,
    /// Bounded queue length; submitters await (backpressure) when it is full.
    pub queue_capacity: usize,
}

struct Envelope<J, R> {
    job: J,
    weight: usize,
    reply: oneshot::Sender<Result<R, AppError>>,
}

pub struct Batcher<J, R> {
    tx: mpsc::Sender<Envelope<J, R>>,
}

impl<J, R> Batcher<J, R>
where
    J: Send + 'static,
    R: Send + 'static,
{
    /// Spawns the worker on the current Tokio runtime. The worker exits once the
    /// `Batcher` is dropped and the queue drains.
    pub fn spawn<E, Fut>(name: impl Into<String>, config: BatcherConfig, exec: E) -> Self
    where
        E: Fn(Vec<J>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Vec<Result<R, AppError>>> + Send + 'static,
    {
        let (tx, rx) = mpsc::channel(config.queue_capacity.max(1));
        let config = BatcherConfig {
            max_weight: config.max_weight.max(1),
            concurrency: config.concurrency.max(1),
            ..config
        };
        tokio::spawn(worker(name.into(), rx, config, Arc::new(exec)));
        Self { tx }
    }

    pub async fn submit(&self, job: J, weight: usize) -> Result<R, AppError> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(Envelope {
                job,
                weight: weight.max(1),
                reply,
            })
            .await
            .map_err(|_| AppError::Internal("batch scheduler is shut down".to_string()))?;
        rx.await.map_err(|_| {
            AppError::Internal("batch scheduler dropped the request (worker failure)".to_string())
        })?
    }
}

async fn worker<J, R, E, Fut>(
    name: String,
    mut rx: mpsc::Receiver<Envelope<J, R>>,
    config: BatcherConfig,
    exec: Arc<E>,
) where
    J: Send + 'static,
    R: Send + 'static,
    E: Fn(Vec<J>) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Vec<Result<R, AppError>>> + Send + 'static,
{
    let slots = Arc::new(Semaphore::new(config.concurrency));
    let mut carry: Option<Envelope<J, R>> = None;

    loop {
        let first = match carry.take() {
            Some(env) => env,
            None => match rx.recv().await {
                Some(env) => env,
                None => break,
            },
        };
        let mut weight = first.weight;
        let mut batch = vec![first];

        if !config.window.is_zero() {
            let deadline = tokio::time::Instant::now() + config.window;
            while weight < config.max_weight && carry.is_none() {
                match tokio::time::timeout_at(deadline, rx.recv()).await {
                    Ok(Some(env)) => admit(env, &mut batch, &mut weight, &mut carry, &config),
                    _ => break,
                }
            }
        }

        let Ok(permit) = slots.clone().acquire_owned().await else {
            break;
        };

        // Everything that queued while the device was busy joins this dispatch.
        while weight < config.max_weight && carry.is_none() {
            match rx.try_recv() {
                Ok(env) => admit(env, &mut batch, &mut weight, &mut carry, &config),
                Err(_) => break,
            }
        }

        let exec = exec.clone();
        let name = name.clone();
        tokio::spawn(async move {
            let _permit = permit;
            let (jobs, replies): (Vec<J>, Vec<_>) =
                batch.into_iter().map(|env| (env.job, env.reply)).unzip();
            let expected = replies.len();
            let results = exec(jobs).await;
            if results.len() != expected {
                tracing::error!(
                    scheduler = %name,
                    expected,
                    got = results.len(),
                    "batch executor returned a mismatched result count"
                );
                for reply in replies {
                    let _ = reply.send(Err(AppError::Internal(
                        "batch executor returned a mismatched result count".to_string(),
                    )));
                }
                return;
            }
            for (reply, result) in replies.into_iter().zip(results) {
                // The client may have disconnected; dropping the result is correct then.
                let _ = reply.send(result);
            }
        });
    }
}

fn admit<J, R>(
    env: Envelope<J, R>,
    batch: &mut Vec<Envelope<J, R>>,
    weight: &mut usize,
    carry: &mut Option<Envelope<J, R>>,
    config: &BatcherConfig,
) {
    if *weight + env.weight > config.max_weight {
        *carry = Some(env);
    } else {
        *weight += env.weight;
        batch.push(env);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    fn config(max_weight: usize, concurrency: usize) -> BatcherConfig {
        BatcherConfig {
            max_weight,
            window: Duration::ZERO,
            concurrency,
            queue_capacity: 1024,
        }
    }

    #[tokio::test]
    async fn single_job_round_trips() {
        let b: Batcher<u32, u32> =
            Batcher::spawn("t", config(4, 1), |jobs: Vec<u32>| async move {
                jobs.into_iter().map(|j| Ok(j * 2)).collect()
            });
        assert_eq!(b.submit(21, 1).await.unwrap(), 42);
    }

    #[tokio::test]
    async fn queued_jobs_coalesce_while_device_is_busy() {
        let sizes = Arc::new(Mutex::new(Vec::new()));
        let seen = sizes.clone();
        let b: Arc<Batcher<u32, u32>> = Arc::new(Batcher::spawn(
            "t",
            config(8, 1),
            move |jobs: Vec<u32>| {
                let seen = seen.clone();
                async move {
                    seen.lock().unwrap().push(jobs.len());
                    tokio::time::sleep(Duration::from_millis(60)).await;
                    jobs.into_iter().map(|j| Ok(j + 1)).collect()
                }
            },
        ));

        let first = {
            let b = b.clone();
            tokio::spawn(async move { b.submit(0, 1).await })
        };
        tokio::time::sleep(Duration::from_millis(15)).await;
        let rest: Vec<_> = (1..=5u32)
            .map(|i| {
                let b = b.clone();
                tokio::spawn(async move { b.submit(i, 1).await })
            })
            .collect();

        assert_eq!(first.await.unwrap().unwrap(), 1);
        for (i, h) in rest.into_iter().enumerate() {
            assert_eq!(h.await.unwrap().unwrap(), i as u32 + 2);
        }
        let sizes = sizes.lock().unwrap().clone();
        assert_eq!(sizes, vec![1, 5]);
    }

    #[tokio::test]
    async fn max_weight_bounds_each_dispatch_and_oversize_runs_alone() {
        let sizes = Arc::new(Mutex::new(Vec::new()));
        let seen = sizes.clone();
        let b: Arc<Batcher<usize, usize>> = Arc::new(Batcher::spawn(
            "t",
            config(4, 1),
            move |jobs: Vec<usize>| {
                let seen = seen.clone();
                async move {
                    seen.lock().unwrap().push(jobs.iter().sum::<usize>());
                    tokio::time::sleep(Duration::from_millis(40)).await;
                    jobs.into_iter().map(Ok).collect()
                }
            },
        ));

        let blocker = {
            let b = b.clone();
            tokio::spawn(async move { b.submit(1, 1).await })
        };
        tokio::time::sleep(Duration::from_millis(10)).await;
        // weights: 3, 3, 9 (oversize), 1
        let hs: Vec<_> = [3usize, 3, 9, 1]
            .into_iter()
            .map(|w| {
                let b = b.clone();
                tokio::spawn(async move { b.submit(w, w).await })
            })
            .collect();
        blocker.await.unwrap().unwrap();
        for h in hs {
            h.await.unwrap().unwrap();
        }
        let sizes = sizes.lock().unwrap().clone();
        assert!(sizes.iter().all(|&w| w <= 4 || w == 9), "{sizes:?}");
        assert!(sizes.contains(&9));
        assert_eq!(sizes.iter().sum::<usize>(), 1 + 3 + 3 + 9 + 1);
    }

    #[tokio::test]
    async fn executor_panic_returns_error_instead_of_hanging() {
        let b: Batcher<u32, u32> =
            Batcher::spawn("t", config(4, 1), |_jobs: Vec<u32>| async move {
                panic!("boom");
            });
        let err = tokio::time::timeout(Duration::from_secs(2), b.submit(1, 1))
            .await
            .expect("must not hang")
            .unwrap_err();
        assert!(err.to_string().contains("worker failure"));
        // The scheduler keeps serving after a failed dispatch.
        let err2 = tokio::time::timeout(Duration::from_secs(2), b.submit(2, 1))
            .await
            .expect("must not hang");
        assert!(err2.is_err());
    }

    #[tokio::test]
    async fn per_job_errors_are_isolated() {
        let b: Arc<Batcher<i32, i32>> = Arc::new(Batcher::spawn(
            "t",
            config(8, 1),
            |jobs: Vec<i32>| async move {
                jobs.into_iter()
                    .map(|j| {
                        if j < 0 {
                            Err(AppError::InvalidInput("negative".into()))
                        } else {
                            Ok(j)
                        }
                    })
                    .collect()
            },
        ));
        let (a, c) = tokio::join!(b.submit(-1, 1), b.submit(7, 1));
        assert!(a.is_err());
        assert_eq!(c.unwrap(), 7);
    }
}
