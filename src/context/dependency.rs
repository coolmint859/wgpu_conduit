use std::{cell::RefCell, collections::HashSet, fmt::Debug, hash::Hash, ops::Deref};

use crate::{BindGroupId, PipelineId};

/// A resource that references other resources as a dependency
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum GpuDependent {
    BindGroup(BindGroupId),
    Pipeline(PipelineId)
}

impl GpuDependent {
    /// Returns this dependent as a `BindGroupId`, if possible, else `None`
    pub fn as_bind_group(&self) -> Option<&BindGroupId> {
        match self {
            GpuDependent::BindGroup(id) => Some(id),
            _ => None
        }
    }

    /// Returns this dependent as a `PipelineId`, if possible, else `None`
    pub fn as_pipeline(&self) -> Option<&PipelineId> {
        match self {
            GpuDependent::Pipeline(id) => Some(id),
            _ => None
        }
    }
}

impl From<&BindGroupId> for GpuDependent {
    fn from(bg_id: &BindGroupId) -> Self {
        Self::BindGroup(*bg_id)
    }
}

impl From<&PipelineId> for GpuDependent {
    fn from(pip_id: &PipelineId) -> Self {
        Self::Pipeline(*pip_id)
    }
}

/// A lightweight container for types that are used as dependencies for some other type.
#[derive(Debug, Clone)]
pub struct GpuDependency<T> {
    resource: T,
    dependents: RefCell<HashSet<GpuDependent>>,
}

impl<T: Clone> GpuDependency<T>{
    pub fn new(resource: T) -> Self {
        Self {
            resource,
            dependents: RefCell::new(HashSet::new())
        }
    }

    /// Add a dependent into the set of known dependents
    pub fn add_dependent(&self, dep: GpuDependent) {
        self.dependents.borrow_mut().insert(dep);
    }

    /// Remove a dependent from the set of known dependents.
    /// 
    /// Returns `true` if the dependent was removed and the number of dependents reaches zero, `false` otherwise.
    pub fn remove_dependent(&self, dep: &GpuDependent) -> bool {
        let mut deps = self.dependents.borrow_mut();
        deps.remove(dep) && deps.is_empty()
    }

    /// Drains and returns the dependent set from this dependency as an iterator .
    pub fn drain_dependents(&self) -> impl IntoIterator<Item = GpuDependent> {
        self.dependents.take().into_iter()
    }

    /// Drains the dependent set and runs a closure `f` over each element in arbitrary order.
    pub fn drain_iter(&self, mut f: impl FnMut(GpuDependent)) {
        let deps = self.drain_dependents();
        for dep in deps {
            f(dep)
        }
    }

    /// Calls a closure `f` over each element in the dependent set in arbitrary order. 
    pub fn iter_deps(&self, mut f: impl FnMut(&GpuDependent)) {
        let guard = self.dependents.borrow();
        for dep in guard.iter() {
            f(dep);
        }
    }

    /// Returns the number of dependents that are known to use this resource.
    pub fn dependent_count(&self) -> usize {
        self.dependents.borrow().len()
    }
}

impl<T> Deref for GpuDependency<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.resource
    }
}