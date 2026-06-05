use clap::{Args as ClapArgs, Parser, Subcommand};

/// LIMLA
#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
pub struct Args {
    /// Path for dataset
    #[arg(short, long)]
    pub path: String,

    /// train % for split in folder (Example: 0.7)
    #[arg(short = 'r', long, default_value_t = 0.8)]
    pub train: f32,

    /// val % for split in folder (Example: 0.15)
    #[arg(short, long, default_value_t = 0.1)]
    pub val: f32,

    /// test % for split in folder (Example: 0.15)
    #[arg(short, long, default_value_t = 0.1)]
    pub test: f32,

    /// variants to generate (Example: "original,1,5,10")
    #[arg(short, long, default_value = "1,5,10")]
    pub quality: String,

    /// output directory (Example: "./compressed")
    #[arg(short, long, default_value = "./compressed")]
    pub output: String,

    /// grayscale images (Example: true)
    #[arg(short, long, default_value_t = false)]
    pub grayscale: bool,

    /// saturation level to compress (Example: true)
    #[arg(short, long, default_value_t = false)]
    pub saturation: bool,

    /// number of independent random split selections to generate in manifest.vls (Example: 3)
    #[arg(short = 'n', long, default_value_t = 1)]
    pub runs: u32,

    /// call cnn to train
    #[command(subcommand)]
    pub cnn: Option<CnnCommand>,
}

#[derive(Subcommand, Debug)]
pub enum CnnCommand {
    /// Train CNN model
    Run(CnnRunArgs),
}

#[derive(ClapArgs, Debug)]
pub struct CnnRunArgs {
    /// model to train (Example: "MobileNetV2")
    #[arg(short, long, default_value = "MobileNetV2")]
    pub model: String,

    /// epochs to train (Example: 50)
    #[arg(short, long, default_value_t = 1)]
    pub epochs: u32,

    /// batch size to train (Example: 32)
    #[arg(short, long, default_value_t = 8)]
    pub batch_size: u32,

    /// patience to train (Example: 3)
    #[arg(short, long, default_value_t = 3)]
    pub patience: u32,

    /// output directory to train (Example: "./out")
    #[arg(short, long, default_value = "./out")]
    pub output_dir: String,
}
