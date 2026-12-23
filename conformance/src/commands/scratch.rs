//! Run-owned collections for the two-engine differ.
use crate::{
    datasets::Vectors,
    engine::{CollectionSpec, Engine},
};
use std::time::{SystemTime, UNIX_EPOCH};

pub(super) fn run_name() -> String {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("conformance_{}_{stamp}", std::process::id())
}

pub(super) struct Scratch<'a> {
    pub engines: &'a [Engine; 2],
    owned: Vec<(&'a Engine, String)>,
}

impl<'a> Scratch<'a> {
    pub fn new(engines: &'a [Engine; 2]) -> Self {
        Self {
            engines,
            owned: Vec::new(),
        }
    }

    /// Remove `name` at `cleanup`. Called before the first upload, so a partial
    /// load is cleaned up too.
    pub fn own(&mut self, engine: &'a Engine, name: &str) {
        self.owned.push((engine, name.to_owned()));
    }

    pub async fn load(
        &mut self,
        engine: &'a Engine,
        name: &str,
        base: &Vectors,
        spec: CollectionSpec,
        order: Option<&[u32]>,
        timeout: u64,
    ) -> anyhow::Result<()> {
        engine.create(name, spec).await?;
        self.own(engine, name);
        engine.populate(name, base, order, timeout).await?;
        Ok(())
    }

    pub async fn cleanup(&mut self) {
        for (engine, name) in self.owned.drain(..).rev() {
            if let Err(error) = engine.delete_collection(&name).await {
                eprintln!(
                    "[{}] failed to remove scratch collection {name}: {error}",
                    engine.label
                );
            }
        }
    }
}
