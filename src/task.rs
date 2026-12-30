use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Canonical task/paradigm for models served by JetOrt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelTask {
    Auto,
    Decision,
    Rerank,
    Embedding,
    Classification,
    Asr,
    Tts,
    Custom,
}

/// Protocol used by a one-shot decision model. This is separate from
/// `ModelTask`: the task is the public capability, while the contract defines
/// how the graph and tokenizer exchange decision scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DecisionContract {
    Auto,
    Gliclass,
    OpenJev,
    CandidateLogits,
    TokenLogits,
    D1,
}

impl DecisionContract {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gliclass => "gliclass",
            Self::OpenJev => "openjev",
            Self::CandidateLogits => "candidate_logits",
            Self::TokenLogits => "token_logits",
            Self::D1 => "d1",
        }
    }

    pub fn from_str_tolerant(s: &str) -> Self {
        let lower = s.trim().to_ascii_lowercase().replace(['-', '_'], "");
        match lower.as_str() {
            "" | "auto" | "default" => Self::Auto,
            "gliclass" => Self::Gliclass,
            "openjev" | "jev" | "laya" => Self::OpenJev,
            "candidatelogits" | "options" | "optionlogits" => Self::CandidateLogits,
            "tokenlogits" | "vocablogits" | "vocabularylogits" => Self::TokenLogits,
            "d1" => Self::D1,
            _ => Self::Auto,
        }
    }
}

impl Serialize for DecisionContract {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for DecisionContract {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        Ok(Self::from_str_tolerant(&s))
    }
}

impl std::fmt::Display for DecisionContract {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

impl ModelTask {
    pub const AUDIO: ModelTask = ModelTask::Asr;
    pub const UNKNOWN: ModelTask = ModelTask::Custom;
    #[allow(non_upper_case_globals)]
    pub const Audio: ModelTask = ModelTask::Asr;
    #[allow(non_upper_case_globals)]
    pub const Unknown: ModelTask = ModelTask::Custom;

    pub fn as_str(&self) -> &'static str {
        match self {
            ModelTask::Auto => "auto",
            ModelTask::Decision => "decision",
            ModelTask::Rerank => "rerank",
            ModelTask::Embedding => "embedding",
            ModelTask::Classification => "classification",
            ModelTask::Asr => "asr",
            ModelTask::Tts => "tts",
            ModelTask::Custom => "custom",
        }
    }

    pub fn from_str_tolerant(s: &str) -> Self {
        let lower = s.trim().to_ascii_lowercase().replace(['-', '_'], "");
        match lower.as_str() {
            "decision" | "decider" | "systemone" | "system1" | "choice" => ModelTask::Decision,
            "rerank" | "reranker" | "crossencoder" => ModelTask::Rerank,
            "embedding" | "embeddings" | "featureextraction" => ModelTask::Embedding,
            "classification" | "classifier" | "sequenceclassification" | "textclassification" => {
                ModelTask::Classification
            }
            "asr" | "audio" | "transcription" => ModelTask::Asr,
            "tts" | "texttospeech" | "speech" | "speechsynthesis" | "synthesis" => ModelTask::Tts,
            "custom" | "raw" | "tensor" => ModelTask::Custom,
            "auto" | "default" | "" => ModelTask::Auto,
            _ => ModelTask::Auto,
        }
    }
}

impl Serialize for ModelTask {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ModelTask {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        Ok(ModelTask::from_str_tolerant(&s))
    }
}

impl std::fmt::Display for ModelTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn names_are_read_tolerantly() {
        for (name, task) in [
            ("decider", ModelTask::Decision),
            ("system_one", ModelTask::Decision),
            ("Reranker", ModelTask::Rerank),
            ("feature-extraction", ModelTask::Embedding),
            ("sequence-classification", ModelTask::Classification),
            ("audio", ModelTask::Asr),
            ("auto", ModelTask::Auto),
        ] {
            assert_eq!(ModelTask::from_str_tolerant(name), task, "{name}");
        }
        for (name, contract) in [
            ("candidate-logits", DecisionContract::CandidateLogits),
            ("vocab_logits", DecisionContract::TokenLogits),
            ("d1", DecisionContract::D1),
        ] {
            assert_eq!(
                DecisionContract::from_str_tolerant(name),
                contract,
                "{name}"
            );
        }
    }
}
