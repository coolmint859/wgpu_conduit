use std::{collections::HashMap, ops::Range};

use wgpu::PollError;

use crate::{BufferId, BufferReader, GpuContext, MapError, PollReadType};

/// Represents an unresolved `BufferReader` or `BufferWriter`.
pub struct Unresolved;

/// Represents a resolved `BufferReader` or `BufferWriter`.
pub struct Resolved {
    /// The handle to the buffer to be mapped
    pub(crate) buf: wgpu::Buffer,
    /// The range aligned to `wgpu::MAP_ALIGNMENT`, containing the whole range requested by read requests. Used when requesting the buffer slice upon successful mapping.
    pub(crate) map_range: Range<u64>,
}

/// Handles buffer read/write operations. Intended to be used with a `GpuExecutor`
pub struct BufferMapHandler {
    readers: HashMap<BufferId, BufferReader<Unresolved>>
}

impl BufferMapHandler {
    pub fn new() -> Self {
        Self {
            readers: HashMap::new()
        }
    }

    /// Request a buffer read operation.
    pub fn request_read<F>(&mut self, id: BufferId, range: Range<u64>, on_map: F) 
    where F: FnOnce(&[u8]) + Send + 'static
    {
        match self.readers.get_mut(&id) {
            Some(reader) => reader.request(range, on_map),
            None => { 
                let mut reader = BufferReader::new(id);
                reader.request(range, on_map);
                self.readers.insert(id, reader); 
            }
        };
    }

    /// Process read requests and map their accompanying buffers for them.
    /// 
    /// All buffers are mapped once, and all requests are processed together.
    /// 
    /// If used in a `GpuExecutor`, call this method *after* submitting the command buffer.
    pub fn read_buffers(&mut self, context: &mut GpuContext, poll_op: PollReadType) -> Result<(), MapError> {
        let readers = std::mem::take(&mut self.readers);

        // Return early if there are no readers (and therefore no requests)
        if readers.is_empty() { return Ok(()) }

        let mut resolved_readers = Vec::new();
        for (_, reader) in readers.into_iter() {
            resolved_readers.push(reader.resolve(context)?);
        }

        for reader in resolved_readers {
            reader.map_read();
        }

        match context.gpu_handle().device.poll(poll_op.into()) {
            Err(e) => {
                match e {
                    PollError::Timeout => return Err(MapError::PollTimeout),
                    _ => {}
                }
            }
            _ => {}
        };

        Ok(())
    }
}