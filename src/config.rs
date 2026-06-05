use indicatif::ProgressBar;

use crate::image::transform::ImageTransform;

pub struct SplitConfig {
    pub train: f32,
    pub val: f32,
    pub test: f32,
}

impl Default for SplitConfig {
    fn default() -> Self {
        SplitConfig {
            train: 0.8,
            val: 0.1,
            test: 0.1,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct QualitySelection {
    pub include_original: bool,
    pub jpeg_levels: Vec<u8>,
}

impl QualitySelection {
    pub fn len(&self) -> usize {
        self.jpeg_levels.len() + usize::from(self.include_original)
    }
}

pub fn parse_quality_levels(
    quality_str: &str,
) -> Result<QualitySelection, Box<dyn std::error::Error + Send + Sync>> {
    let mut selection = QualitySelection {
        include_original: false,
        jpeg_levels: Vec::new(),
    };

    for token in quality_str.split(',').map(str::trim) {
        if token.eq_ignore_ascii_case("original") {
            selection.include_original = true;
            continue;
        }

        let quality = token
            .parse::<u8>()
            .map_err(|e| format!("Invalid quality level '{}': {}", token, e))?;
        selection.jpeg_levels.push(quality);
    }

    Ok(selection)
}

/// Bundles all parameters needed during compression, replacing the long parameter lists
/// that previously appeared on `compress_image_to_split` and `process_split`.
pub struct CompressionContext<'a> {
    pub output: &'a str,
    pub include_original: bool,
    pub quality_levels: &'a [u8],
    pub bar: &'a ProgressBar,
    pub transforms: Vec<Box<dyn ImageTransform + Send + Sync>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_split_config_default() {
        let config = SplitConfig::default();
        assert_eq!(config.train, 0.8);
        assert_eq!(config.val, 0.1);
        assert_eq!(config.test, 0.1);
    }

    #[test]
    fn test_parse_quality_levels_accepts_original_and_jpeg() {
        let selection = parse_quality_levels("original,10,5,1").unwrap();

        assert_eq!(
            selection,
            QualitySelection {
                include_original: true,
                jpeg_levels: vec![10, 5, 1],
            }
        );
        assert_eq!(selection.len(), 4);
    }

    #[test]
    fn test_parse_quality_levels_preserves_numeric_only_input() {
        let selection = parse_quality_levels("1,5,10").unwrap();

        assert!(!selection.include_original);
        assert_eq!(selection.jpeg_levels, vec![1, 5, 10]);
    }

    #[test]
    fn test_parse_quality_levels_rejects_unknown_token() {
        assert!(parse_quality_levels("original,lossless").is_err());
    }
}
