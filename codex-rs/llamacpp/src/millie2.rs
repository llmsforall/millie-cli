use std::io;
use std::path::Path;
use std::path::PathBuf;

use tokio::process::Command;

use crate::LlamaCppLaunchConfig;

const ENV_QUANT: &str = "MILLIE_INTERNAL_RUNTIME_QUANT";

#[derive(Clone, Copy, Debug)]
pub enum Millie2Quant {
    Q3,
    Ternary,
}

impl Millie2Quant {
    pub fn from_slug(slug: &str) -> Option<Self> {
        match slug {
            "millie-2-q3" => Some(Self::Q3),
            "millie-2-ternary" => Some(Self::Ternary),
            _ => None,
        }
    }

    pub fn from_env() -> Option<Self> {
        match std::env::var(ENV_QUANT).as_deref() {
            Ok("q3") => Some(Self::Q3),
            Ok("ternary") => Some(Self::Ternary),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Q3 => "q3",
            Self::Ternary => "ternary",
        }
    }

    pub fn model_filename(self) -> &'static str {
        match self {
            Self::Q3 => "Millie-2-Q3.gguf",
            Self::Ternary => "Millie-2-Ternary.gguf",
        }
    }

    fn file_size(self) -> u64 {
        match self {
            Self::Q3 => 56_341_281_376,
            Self::Ternary => 36_892_250_112,
        }
    }

    pub fn launcher() -> Option<PathBuf> {
        std::env::var_os("MILLIE2_SERVER_BIN")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                let executable = std::env::current_exe().ok()?;
                Some(executable.parent()?.join("millie-chat"))
            })
    }

    pub fn configure_launch(self, model: &Path, context: Option<i64>) -> io::Result<()> {
        if !cfg!(any(
            all(target_os = "macos", target_arch = "aarch64"),
            all(target_os = "linux", target_arch = "x86_64")
        )) {
            return Err(io::Error::other(
                "Managed Millie 2 serving requires Apple Silicon with macOS 26+ or Linux x86-64 with Vulkan.",
            ));
        }
        if !Self::launcher().is_some_and(|path| path.is_file()) {
            return Err(io::Error::other(
                "Install the CLI bundle with Millie Runtime or set MILLIE2_SERVER_BIN to the runtime bin/millie-chat launcher.",
            ));
        }
        if model.file_name().and_then(|n| n.to_str()) != Some(self.model_filename())
            || !model
                .metadata()
                .is_ok_and(|data| data.is_file() && data.len() == self.file_size())
        {
            return Err(io::Error::other(format!(
                "Expected the complete release file {} at {}. Use --llama-model-path to point to the downloaded model.",
                self.model_filename(),
                model.display()
            )));
        }
        let context = context.unwrap_or(32768).to_string();
        // SAFETY: the CLI and its other local-provider setup use these env
        // exports during startup so the server supervisor inherits the selection.
        unsafe {
            std::env::set_var(ENV_QUANT, self.name());
            std::env::set_var(super::ENV_MODEL_PATH, model);
            if std::env::var_os(super::ENV_CTX_SIZE).is_none() {
                std::env::set_var(super::ENV_CTX_SIZE, context);
            }
        }
        Self::configure_sampling();
        Ok(())
    }

    pub fn configure_sampling() {
        // SAFETY: provider startup exports defaults before the client begins requests.
        unsafe {
            for (name, value) in [
                (super::ENV_TEMPERATURE, "1"),
                (super::ENV_TOP_P, "0.95"),
                (super::ENV_TOP_K, "20"),
                (super::ENV_MIN_P, "0"),
                (super::ENV_MAX_OUTPUT_TOKENS, "2048"),
                ("MILLIE_LLAMACPP_THINKING_BUDGET", "0"),
                ("MILLIE_LLAMACPP_REPEAT_STOP", "false"),
            ] {
                if std::env::var_os(name).is_none() {
                    std::env::set_var(name, value);
                }
            }
        }
    }

    pub(super) fn command(
        self,
        config: &LlamaCppLaunchConfig,
        scratch: &Path,
    ) -> io::Result<Command> {
        let directory = config
            .model_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let context = config.ctx_size.unwrap_or(32768);
        let yarn = match context {
            1..=262144 => 1,
            262145..=524288 => 2,
            524289..=1000000 => 4,
            _ => {
                return Err(io::Error::other(
                    "Millie 2 context must be between 1 and 1,000,000 tokens.",
                ));
            }
        };
        let mut command = if cfg!(target_os = "macos") {
            // Exec the native server so the supervisor can reap it and remove scratch.
            let mut cmd = Command::new("python3");
            let helper = std::env::current_exe()?.with_file_name("millie-managed-mac.py");
            cmd.arg(helper)
                .arg(&config.server_bin)
                .arg(directory)
                .arg(scratch)
                .arg(self.name())
                .arg(yarn.to_string())
                .arg(config.port.to_string());
            cmd
        } else {
            let mut cmd = Command::new(&config.server_bin);
            cmd.arg(directory)
                .arg("--port")
                .arg(config.port.to_string())
                .arg("--context")
                .arg(context.to_string())
                .arg("--yarn-factor")
                .arg(yarn.to_string());
            cmd
        };
        command.env("PYTHONDONTWRITEBYTECODE", "1");
        Ok(command)
    }
}

pub(super) struct Scratch(PathBuf);

impl Scratch {
    pub(super) fn create(port: u16) -> io::Result<Self> {
        let path = super::server_log_path()
            .with_file_name(format!("millie2-kv-{port}-{}", std::process::id()));
        std::fs::create_dir(&path)?;
        Ok(Self(path))
    }

    pub(super) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if let Err(error) = std::fs::remove_dir_all(&self.0) {
            tracing::warn!(path = %self.0.display(), %error, "could not remove Millie 2 scratch");
        }
    }
}
