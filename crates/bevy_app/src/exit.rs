use alloc::{boxed::Box, vec::Vec};

use bevy_ecs::{resource::Resource, world::World};

use crate::App;

type ExitTask = Box<dyn FnOnce(&mut World) + Send + Sync>;

/// What has to be done between the last update of an [`App`] and the end of its process.
#[derive(Resource, Default)]
struct ExitTasks(Vec<ExitTask>);

impl App {
    /// Registers work that is done once, after the last update, when a runner is about to return.
    ///
    /// The runners that end with the process do not drop the [`World`]: see [`App::leave`]. Anything that relies
    /// on [`Drop`] to finish its work, such as a buffered file, has to be finished here, or in a system that reads
    /// [`AppExit`](crate::AppExit).
    pub fn add_exit_task(
        &mut self,
        task: impl FnOnce(&mut World) + Send + Sync + 'static,
    ) -> &mut Self {
        self.init_resource::<ExitTasks>();
        self.world_mut()
            .resource_mut::<ExitTasks>()
            .0
            .push(Box::new(task));
        self
    }

    /// Runs the exit tasks, the last registered first, and gives the app up without dropping it.
    ///
    /// Dropping a large world frees each of its entities and assets in turn. The operating system frees the memory
    /// of a process at once when it ends, and has to load what it had paged out to have it freed one by one: a
    /// world of some gigabytes kept its window on screen for most of a minute.
    pub fn leave(mut self) {
        let world = self.world_mut();
        if let Some(ExitTasks(tasks)) = world.remove_resource::<ExitTasks>() {
            for task in tasks.into_iter().rev() {
                task(world);
            }
        }
        core::mem::forget(self);
    }
}

#[cfg(test)]
mod tests {
    use alloc::sync::Arc;
    use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    use super::*;

    #[derive(Resource)]
    struct SaysWhenDropped(Arc<AtomicBool>);

    impl Drop for SaysWhenDropped {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    #[test]
    fn leaving_finishes_the_work_and_drops_nothing() {
        let dropped = Arc::new(AtomicBool::new(false));
        let order = Arc::new(AtomicU32::new(0));
        let mut app = App::empty();
        app.insert_resource(SaysWhenDropped(dropped.clone()));
        for digit in [1, 2] {
            let order = order.clone();
            app.add_exit_task(move |world| {
                assert!(world.contains_resource::<SaysWhenDropped>());
                order.store(
                    order.load(Ordering::Relaxed) * 10 + digit,
                    Ordering::Relaxed,
                );
            });
        }
        app.leave();
        assert_eq!(order.load(Ordering::Relaxed), 21);
        assert!(!dropped.load(Ordering::Relaxed));
    }
}
