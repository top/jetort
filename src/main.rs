use clap::Parser;
use jetort::api::create_router;
use jetort::backend::runtime;
use jetort::config::AppConfig;
use jetort::serve::{compile_from_stdin, ModelRegistry};
use std::env;
use std::net::SocketAddr;
use tracing::info;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

#[derive(Parser, Debug)]
#[command(
    name = "jetort",
    about = "Inference server for models that answer in one forward pass"
)]
struct Args {
    #[arg(short, long, default_value = "config.yaml")]
    config: String,

    /// Internal: build the TensorRT engine of the model described on stdin, then exit.
    #[arg(long, hide = true)]
    compile_model: Option<String>,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    // Loads CUDA kernels on first use, which saves device memory and startup time.
    if env::var_os("CUDA_MODULE_LOADING").is_none() {
        env::set_var("CUDA_MODULE_LOADING", "LAZY");
    }
    if args.compile_model.is_some() {
        init_tracing("info");
        runtime::init(None)?; // the parent passes the library path in the environment
        return Ok(compile_from_stdin()?);
    }

    let config = AppConfig::load_from_file(&args.config)?;
    init_tracing(&config.server.log_level);
    info!(
        config = %args.config,
        models = config.models.len(),
        cuda = cfg!(feature = "cuda"),
        tensorrt = cfg!(feature = "tensorrt"),
        coreml = cfg!(feature = "coreml"),
        "server startup begin"
    );
    if let Some(path) = &config.server.ort_dylib_path {
        env::set_var("ORT_DYLIB_PATH", path);
    }
    runtime::init(config.server.ort_dylib_path.as_deref())?;

    let address: SocketAddr = format!("{}:{}", config.server.host, config.server.port).parse()?;
    let listener = tokio::net::TcpListener::bind(address).await?;
    info!(%address, "server listening");

    // Models load behind the open port: health checks answer and ready models serve at once.
    let registry = ModelRegistry::new();
    registry.register(&config);
    let startup = registry.clone();
    tokio::spawn(async move { startup.start(&config).await });

    let app = create_router(registry).into_make_service_with_connect_info::<SocketAddr>();
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    info!("server stopped");
    Ok(())
}

fn init_tracing(level: &str) {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| format!("jetort={level},ort=warn,tower_http=warn").into());
    tracing_subscriber::registry()
        .with(filter)
        .with(tracing_subscriber::fmt::layer().compact())
        .init();
}

async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("Failed to install Ctrl+C signal handler");
    };

    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("Failed to install SIGTERM signal handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {
            info!("Received Ctrl+C interrupt signal");
        },
        _ = terminate => {
            info!("Received SIGTERM terminate signal");
        },
    }
}
