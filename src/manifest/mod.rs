pub mod builder;
pub mod writer;

pub struct ManifestRun {
    pub id: u32,
    pub train: Vec<String>,
    pub val: Vec<String>,
    pub test: Vec<String>,
}

pub struct Manifest {
    pub runs: Vec<ManifestRun>,
}
