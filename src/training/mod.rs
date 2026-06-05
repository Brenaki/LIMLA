use std::process::Command;

use crate::cli::CnnRunArgs;

pub fn train_cnn(
    output: &str,
    quality_levels: &[u8],
    cnn_args: &CnnRunArgs,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let quality = quality_levels
        .first()
        .ok_or("CNN training requires at least one numeric JPEG quality")?;

    let data_dir = if output.starts_with('/') {
        output.to_string()
    } else {
        format!("../{}", output)
    };

    let command = format!(
        "cd cnn && source .venv/bin/activate && python main.py --model {} --data_dir {} --quality {} --epochs {} --batch_size {} --output_dir {} --patience {}",
        cnn_args.model,
        data_dir,
        quality,
        cnn_args.epochs,
        cnn_args.batch_size,
        cnn_args.output_dir,
        cnn_args.patience
    );

    let mut child = Command::new("bash")
        .arg("-c")
        .arg(&command)
        .spawn()
        .expect("process failed to start");

    let status = child.wait().expect("failed to wait for process");

    if !status.success() {
        return Err(
            format!("CNN training failed with exit code: {:?}", status.code()).into(),
        );
    }

    println!("CNN trained successfully");

    Ok(())
}
