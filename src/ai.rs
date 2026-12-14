//! AI integration — daimon/hoosh client for kana.

use serde::{Deserialize, Serialize};

use crate::error::{KanaError, Result};

/// Connection settings for the daimon agent registry.
#[derive(Clone, Serialize, Deserialize)]
pub struct DaimonConfig {
    /// Base URL, e.g. `https://daimon.example:8090`. A trailing `/` is ignored.
    pub endpoint: String,
    /// Bearer token sent as `Authorization: Bearer …`. Prefer an `https`
    /// endpoint when this is set.
    pub api_key: Option<String>,
}

/// `Debug` redacts the API key so it cannot leak into logs.
impl std::fmt::Debug for DaimonConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DaimonConfig")
            .field("endpoint", &self.endpoint)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

impl Default for DaimonConfig {
    fn default() -> Self {
        Self {
            endpoint: "http://localhost:8090".into(),
            api_key: None,
        }
    }
}

/// Connection settings for the hoosh inference gateway.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HooshConfig {
    /// Base URL of the gateway.
    pub endpoint: String,
}

impl Default for HooshConfig {
    fn default() -> Self {
        Self {
            endpoint: "http://localhost:8088".into(),
        }
    }
}

/// HTTP client for the daimon agent registry.
pub struct DaimonClient {
    config: DaimonConfig,
    client: reqwest::Client,
}

impl DaimonClient {
    /// Build a client with a 30 s request timeout.
    pub fn new(config: DaimonConfig) -> Result<Self> {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .map_err(|e| KanaError::invalid(format!("failed to build HTTP client: {e}")))?;
        Ok(Self { config, client })
    }

    /// Register kana as an agent and return the assigned `agent_id`.
    pub async fn register_agent(&self) -> Result<String> {
        let body = serde_json::json!({
            "name": "kana",
            "capabilities": ["quantum_state", "operators", "entanglement", "circuits"],
        });
        let mut req = self
            .client
            .post(format!(
                "{}/v1/agents/register",
                self.config.endpoint.trim_end_matches('/')
            ))
            .json(&body);
        if let Some(ref key) = self.config.api_key {
            req = req.header("Authorization", format!("Bearer {key}"));
        }
        let resp = req
            .send()
            .await
            .map_err(|e| KanaError::invalid(format!("registration request failed: {e}")))?;
        if !resp.status().is_success() {
            return Err(KanaError::invalid(format!(
                "registration failed with status {}",
                resp.status()
            )));
        }
        let data: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| KanaError::invalid(format!("invalid registration response: {e}")))?;
        data["agent_id"]
            .as_str()
            .map(String::from)
            .ok_or_else(|| KanaError::invalid("registration response missing 'agent_id' field"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let c = DaimonConfig::default();
        assert_eq!(c.endpoint, "http://localhost:8090");
        assert!(c.api_key.is_none());
    }

    #[test]
    fn test_hoosh_default() {
        let c = HooshConfig::default();
        assert_eq!(c.endpoint, "http://localhost:8088");
    }

    #[test]
    fn test_daimon_client_new() {
        let config = DaimonConfig::default();
        let client = DaimonClient::new(config);
        assert!(client.is_ok());
    }

    #[test]
    fn test_daimon_config_with_api_key() {
        let c = DaimonConfig {
            endpoint: "https://custom.host:9090".into(),
            api_key: Some("test-key".into()),
        };
        assert_eq!(c.api_key.as_deref(), Some("test-key"));
    }

    #[test]
    fn test_daimon_config_debug_redacts_api_key() {
        let c = DaimonConfig {
            endpoint: "http://example.com".into(),
            api_key: Some("super-secret-token".into()),
        };
        let debug = format!("{c:?}");
        assert!(!debug.contains("super-secret-token"));
        assert!(debug.contains("<redacted>"));
        assert!(debug.contains("http://example.com"));
    }

    #[test]
    fn test_daimon_config_serde_roundtrip() {
        let c = DaimonConfig {
            endpoint: "http://example.com".into(),
            api_key: Some("key123".into()),
        };
        let json = serde_json::to_string(&c).unwrap();
        let back: DaimonConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back.endpoint, c.endpoint);
        assert_eq!(back.api_key, c.api_key);
    }

    #[test]
    fn test_hoosh_config_serde_roundtrip() {
        let c = HooshConfig::default();
        let json = serde_json::to_string(&c).unwrap();
        let back: HooshConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back.endpoint, c.endpoint);
    }
}
