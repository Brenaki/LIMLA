pub mod builder;
pub mod writer;

#[derive(Debug, PartialEq, Eq)]
pub struct ManifestQuality {
    pub id: u32,
    pub kind: &'static str,
    pub path: String,
    pub quality_factor: u8,
}

pub struct ManifestRun {
    pub id: u32,
    pub train: Vec<String>,
    pub val: Vec<String>,
    pub test: Vec<String>,
}

pub struct Manifest {
    pub runs: Vec<ManifestRun>,
}
