//! A fixed set of sessions shared by worker threads, first come, first served.
//!
//! The order matters: a request of several passes would otherwise take the session back before
//! a waiting thread has woken up, and the others would starve until it is done.

use parking_lot::{Condvar, Mutex};
use std::ops::{Deref, DerefMut};

pub struct Pool<T> {
    queue: Mutex<Queue<T>>,
    changed: Condvar,
}

struct Queue<T> {
    items: Vec<T>,
    next_ticket: u64,
    now_serving: u64,
}

/// Exclusive use of one pooled item; it goes back when dropped, also during a panic.
pub struct Guard<'a, T> {
    item: Option<T>,
    pool: &'a Pool<T>,
}

impl<T> Pool<T> {
    pub fn new(items: Vec<T>) -> Self {
        Self {
            queue: Mutex::new(Queue {
                items,
                next_ticket: 0,
                now_serving: 0,
            }),
            changed: Condvar::new(),
        }
    }

    /// Blocks until an item is free and everyone who asked earlier has got one.
    pub fn acquire(&self) -> Guard<'_, T> {
        let mut queue = self.queue.lock();
        let ticket = queue.next_ticket;
        queue.next_ticket += 1;
        loop {
            if queue.now_serving == ticket {
                if let Some(item) = queue.items.pop() {
                    queue.now_serving += 1;
                    // The next in line may be able to take another free item.
                    self.changed.notify_all();
                    return Guard {
                        item: Some(item),
                        pool: self,
                    };
                }
            }
            self.changed.wait(&mut queue);
        }
    }
}

impl<T> Deref for Guard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.item.as_ref().expect("held until drop")
    }
}

impl<T> DerefMut for Guard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        self.item.as_mut().expect("held until drop")
    }
}

impl<T> Drop for Guard<'_, T> {
    fn drop(&mut self) {
        if let Some(item) = self.item.take() {
            self.pool.queue.lock().items.push(item);
            self.pool.changed.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn never_lends_more_than_it_has_and_survives_panics() {
        let pool = Pool::new(vec![(), ()]);
        let (busy, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = pool.acquire();
            panic!("a forward pass failed");
        }));
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    let _guard = pool.acquire();
                    peak.fetch_max(busy.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    busy.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
        assert_eq!(peak.load(Ordering::SeqCst), 2);
        assert_eq!(pool.queue.lock().items.len(), 2);
    }

    #[test]
    fn a_waiting_thread_goes_before_one_that_comes_back() {
        let pool = Pool::new(vec![()]);
        let order = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            let first = pool.acquire();
            scope.spawn(|| {
                let _item = pool.acquire();
                order.lock().push("waiting");
            });
            while pool.queue.lock().next_ticket < 2 {
                std::thread::yield_now();
            }
            drop(first);
            let _again = pool.acquire();
            order.lock().push("came back");
        });
        assert_eq!(*order.lock(), ["waiting", "came back"]);
    }
}
