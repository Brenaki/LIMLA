use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use std::collections::HashMap;
use std::path::PathBuf;

use crate::config::{QualitySelection, SplitConfig};
use crate::manifest::{Manifest, ManifestQuality, ManifestRun};

pub fn build_quality_manifest(selection: &QualitySelection) -> Vec<ManifestQuality> {
    let mut qualities = Vec::with_capacity(selection.len());

    if selection.include_original {
        qualities.push(ManifestQuality {
            id: qualities.len() as u32,
            kind: "original",
            path: "original".to_string(),
            quality_factor: 0,
        });
    }

    for &quality_factor in &selection.jpeg_levels {
        qualities.push(ManifestQuality {
            id: qualities.len() as u32,
            kind: "jpeg",
            path: format!("q{}", quality_factor),
            quality_factor,
        });
    }

    qualities
}

pub struct ManifestBuilder<'a> {
    images_by_class: &'a HashMap<String, Vec<PathBuf>>,
    split_config: &'a SplitConfig,
    num_runs: u32,
}

impl<'a> ManifestBuilder<'a> {
    pub fn new(
        images_by_class: &'a HashMap<String, Vec<PathBuf>>,
        split_config: &'a SplitConfig,
        num_runs: u32,
    ) -> Self {
        ManifestBuilder {
            images_by_class,
            split_config,
            num_runs,
        }
    }

    pub fn build(self) -> Manifest {
        let runs = (1..=self.num_runs)
            .map(|run_id| self.build_run(run_id))
            .collect();
        Manifest { runs }
    }

    fn build_run(&self, run_id: u32) -> ManifestRun {
        let mut train = Vec::new();
        let mut val = Vec::new();
        let mut test = Vec::new();

        // Sort class names for deterministic ordering across runs
        let mut class_names: Vec<&String> = self.images_by_class.keys().collect();
        class_names.sort();

        for (class_idx, class_name) in class_names.iter().enumerate() {
            let images = &self.images_by_class[*class_name];

            // Unique seed per (run, class) for independent shuffles
            let seed = (run_id as u64)
                .wrapping_mul(31337)
                .wrapping_add(class_idx as u64);
            let mut rng = StdRng::seed_from_u64(seed);

            let mut paths: Vec<&PathBuf> = images.iter().collect();
            paths.shuffle(&mut rng);

            let total = paths.len();
            let train_count = (total as f32 * self.split_config.train) as usize;
            let val_count = (total as f32 * self.split_config.val) as usize;

            for img in &paths[0..train_count] {
                if let Some(stem) = img.file_stem() {
                    train.push(format!("{}/{}", class_name, stem.to_string_lossy()));
                }
            }
            for img in &paths[train_count..train_count + val_count] {
                if let Some(stem) = img.file_stem() {
                    val.push(format!("{}/{}", class_name, stem.to_string_lossy()));
                }
            }
            for img in &paths[train_count + val_count..] {
                if let Some(stem) = img.file_stem() {
                    test.push(format!("{}/{}", class_name, stem.to_string_lossy()));
                }
            }
        }

        ManifestRun {
            id: run_id,
            train,
            val,
            test,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn make_images(class: &str, count: usize) -> Vec<PathBuf> {
        (0..count)
            .map(|i| PathBuf::from(format!("{}/img{:03}.jpg", class, i)))
            .collect()
    }

    #[test]
    fn test_build_quality_manifest_includes_original_and_jpegs() {
        let selection = QualitySelection {
            include_original: true,
            jpeg_levels: vec![10, 5, 1],
        };

        let qualities = build_quality_manifest(&selection);

        assert_eq!(qualities.len(), 4);
        assert_eq!(
            qualities[0],
            ManifestQuality {
                id: 0,
                kind: "original",
                path: "original".to_string(),
                quality_factor: 0,
            }
        );
        assert_eq!(
            qualities[1],
            ManifestQuality {
                id: 1,
                kind: "jpeg",
                path: "q10".to_string(),
                quality_factor: 10,
            }
        );
    }

    #[test]
    fn test_split_counts_add_up() {
        let mut images_by_class = HashMap::new();
        images_by_class.insert("cat".to_string(), make_images("cat", 10));
        images_by_class.insert("dog".to_string(), make_images("dog", 10));

        let split_config = SplitConfig {
            train: 0.8,
            val: 0.1,
            test: 0.1,
        };
        let manifest = ManifestBuilder::new(&images_by_class, &split_config, 1).build();
        let run = &manifest.runs[0];

        // train + val + test must cover all images for each class
        let cat_total = 10;
        let cat_in_manifest: usize = [&run.train, &run.val, &run.test]
            .iter()
            .map(|split| split.iter().filter(|s| s.starts_with("cat/")).count())
            .sum();
        assert_eq!(
            cat_in_manifest, cat_total,
            "All cat images must appear in manifest"
        );
    }

    #[test]
    fn test_no_overlap_between_splits() {
        let mut images_by_class = HashMap::new();
        images_by_class.insert("cat".to_string(), make_images("cat", 20));

        let split_config = SplitConfig {
            train: 0.8,
            val: 0.1,
            test: 0.1,
        };
        let manifest = ManifestBuilder::new(&images_by_class, &split_config, 1).build();
        let run = &manifest.runs[0];

        let train_set: HashSet<_> = run.train.iter().collect();
        let val_set: HashSet<_> = run.val.iter().collect();
        let test_set: HashSet<_> = run.test.iter().collect();

        assert!(
            train_set.is_disjoint(&val_set),
            "train and val must not overlap"
        );
        assert!(
            train_set.is_disjoint(&test_set),
            "train and test must not overlap"
        );
        assert!(
            val_set.is_disjoint(&test_set),
            "val and test must not overlap"
        );
    }

    #[test]
    fn test_multiple_runs_differ() {
        let mut images_by_class = HashMap::new();
        images_by_class.insert("cat".to_string(), make_images("cat", 20));

        let split_config = SplitConfig {
            train: 0.7,
            val: 0.15,
            test: 0.15,
        };
        let manifest = ManifestBuilder::new(&images_by_class, &split_config, 3).build();

        assert_eq!(manifest.runs.len(), 3);
        // Different runs should produce different train sets (different shuffles)
        let run1_train: HashSet<_> = manifest.runs[0].train.iter().collect();
        let run2_train: HashSet<_> = manifest.runs[1].train.iter().collect();
        assert_ne!(
            run1_train, run2_train,
            "Different runs should produce different splits"
        );
    }

    #[test]
    fn test_runs_are_deterministic() {
        let mut images_by_class = HashMap::new();
        images_by_class.insert("cat".to_string(), make_images("cat", 10));

        let split_config = SplitConfig {
            train: 0.8,
            val: 0.1,
            test: 0.1,
        };

        let manifest_a = ManifestBuilder::new(&images_by_class, &split_config, 2).build();
        let manifest_b = ManifestBuilder::new(&images_by_class, &split_config, 2).build();

        assert_eq!(
            manifest_a.runs[0].train, manifest_b.runs[0].train,
            "Same run must be deterministic"
        );
        assert_eq!(
            manifest_a.runs[1].train, manifest_b.runs[1].train,
            "Same run must be deterministic"
        );
    }
}
