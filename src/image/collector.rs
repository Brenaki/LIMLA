use glob::glob;
use std::collections::HashMap;
use std::path::PathBuf;

pub fn collect_images_by_class(
    input_path: &str,
) -> Result<HashMap<String, Vec<PathBuf>>, Box<dyn std::error::Error + Send + Sync>> {
    let mut images_by_class: HashMap<String, Vec<PathBuf>> = HashMap::new();

    let patterns = vec![
        format!("{}/**/*.jpg", input_path),
        format!("{}/**/*.jpeg", input_path),
    ];

    let mut paths = Vec::new();
    for pattern in patterns {
        let found: Vec<_> = glob(&pattern)
            .expect("Failed to read glob pattern")
            .filter_map(Result::ok)
            .collect();
        paths.extend(found);
    }

    for path in paths {
        if let Some(parent) = path.parent()
            && let Some(class_name) = parent.file_name()
        {
            let class_str = class_name.to_string_lossy().to_string();
            images_by_class.entry(class_str).or_default().push(path);
        }
    }

    Ok(images_by_class)
}
