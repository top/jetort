//! A fixed set of sessions shared by worker threads.

use parking_lot::{Condvar, Mutex};
use std::ops::{Deref, DerefMut};

pub struct Pool<T> {
    items: Mutex<Vec<T>>,
    returned: Condvar,
}

/// Exclusive use of one pooled item; it goes back when dropped, also during a panic.
pub struct Guard<'a, T> {
    item: Option<T>,
    pool: &'a Pool<T>,
}

impl<T> Pool<T> {
    pub fn new(items: Vec<T>) -> Self {
        Self {
            items: Mutex::new(items),
            returned: Condvar::new(),
        }
    }

    /// Blocks until an item is free.
    pub fn acquire(&self) -> Guard<'_, T> {
        let mut items = self.items.lock();
        loop {
            if let Some(item) = items.pop() {
                return Guard {
                    item: Some(item),
                    pool: self,
                };
            }
            self.returned.wait(&mut items);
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
            self.pool.items.lock().push(item);
            self.pool.returned.notify_one();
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
        assert_eq!(pool.items.lock().len(), 2);
    }
}
