use winit::window::{Window, CursorGrabMode};
use crate::RenderingSurface;

impl RenderingSurface for Window {
    fn dimensions(&self) -> crate::canvas::SurfaceDimensions {
        let size = self.inner_size();
        crate::canvas::SurfaceDimensions { width: size.width, height: size.height }
    }

    fn set_cursor_lock(&self, lock: bool) {
        if lock {
            if self.set_cursor_grab(CursorGrabMode::Locked).is_ok() 
                || self.set_cursor_grab(CursorGrabMode::Confined).is_ok()
            {
                self.set_cursor_visible(false);
            }
        } else {
            let _ = self.set_cursor_grab(CursorGrabMode::None);
            self.set_cursor_visible(true);
        }   
    }

    fn request_redraw(&self) {
        self.request_redraw();
    }
}