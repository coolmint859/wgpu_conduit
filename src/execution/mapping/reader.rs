use std::ops::Range;

use crate::{BufferId, GpuContext, MapError, Resolved, Unresolved, cmd_utils};

/// A standalone read request for a buffer. Created when `BufferReader::request()` is called.
pub(crate) struct ReadRequest {
    /// The range that the read includes
    pub(crate) range: Range<u64>,
    pub(crate) on_map: Box<dyn FnOnce(&[u8]) + Send>
}

/// Encapsulates buffer read operations and mapping.
pub struct BufferReader<S> {
    buf_id: BufferId,
    requests: Vec<ReadRequest>,
    state: S,
}

impl BufferReader<Unresolved> {
    pub fn new(buf_id: BufferId) -> Self {
        Self {
            buf_id,
            requests: Vec::new(),
            state: Unresolved
        }
    }

    /// Returns the id to the buffer to be read when mapped
    pub fn buffer_id(&self) -> &BufferId {
        return &self.buf_id;
    }

    /// Request a read operation to be queued for the buffer on this `BufferReader`.
    /// 
    /// This is intended to be used with a `GpuExecutor`. In this case, `on_map` is called only under these conditions:
    /// - Command submission occurs during `GpuExecutor::run()` (`wgpu::Queue::submit()` is called)
    /// - Resolving the buffer and request verification is successful
    /// - Mapping the buffer is successful.
    pub fn request<F>(&mut self, range: Range<u64>, on_map: F) 
    where F: FnOnce(&[u8]) + Send + 'static
    {
        self.requests.push(ReadRequest { range, on_map: Box::new(on_map) });
    }

    /// Resolves the `BufferId` the reader was created with and verifies range boundaries against it.
    /// 
    /// Returns a `BufferReader<Resolved>` when successful, which can used to issue the mapping operation.
    pub(crate) fn resolve(self, context: &mut GpuContext) -> Result<BufferReader<Resolved>, MapError> {
        let buffer = cmd_utils::resolve_map_buffer(context, &self.buf_id)?;
        let ranges = self.requests
            .iter()
            .map(|req| &req.range)
            .collect();

        let valid_range = Range { start: 0, end: buffer.size() };
        let map_range = cmd_utils::pad_ranges(valid_range, ranges)?;

        let state = Resolved {
            buf: buffer,
            map_range,
        };

        Ok(BufferReader {
            buf_id: self.buf_id,
            requests: self.requests,
            state
        })
    }
}

impl BufferReader<Resolved> {
    /// Map the buffer for read operations. Consumes `self`
    /// 
    /// This calls the known request's `on_map` closures after mapping is successful. 
    /// 
    /// Should only be called after `wgpu::Queue::submit()` is called.
    pub fn map_read(self) {
        if self.requests.is_empty() { return; }

        let callback_buf = self.state.buf.clone();
        let map_range = self.state.map_range.clone();

        self.state.buf.map_async(wgpu::MapMode::Read, self.state.map_range.clone(), move |result| {
            let Ok(()) = result else { return; };

            let view = callback_buf.get_mapped_range(map_range.clone());
            for read in self.requests {
                let rel_start = (read.range.start - map_range.start) as usize;
                let rel_end = (read.range.end - map_range.start) as usize;

                (read.on_map)(&view[rel_start..rel_end]);
            }
            drop(view);

            callback_buf.unmap();
        });
    }
}