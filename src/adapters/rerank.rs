//! Query and document to a relevance score (cross-encoder).

use super::sequence::SequenceInputs;
use super::{take, wrong_input, Adapter, Encoded, TaskInput, TaskOutput};
use crate::error::AppError;
use crate::model::Description;
use crate::parts::text;
use crate::tensor::{GraphInfo, Outputs};
use tokenizers::Tokenizer;

pub struct Rerank {
    tokenizer: Tokenizer,
    inputs: SequenceInputs,
    output: String,
    /// The graph already applies a sigmoid.
    is_probability: bool,
    /// Qwen3-Reranker reads one chat prompt instead of a text pair.
    chat_prompt: bool,
}

impl Rerank {
    pub fn new(model: &Description, graph: &GraphInfo) -> Result<Self, AppError> {
        Ok(Self {
            tokenizer: text::load_tokenizer(model.name(), model.tokenizer.as_deref())?,
            inputs: SequenceInputs::new(model, graph),
            output: graph.pick_output(&["logits"])?,
            is_probability: graph.outputs.iter().any(|output| {
                matches!(
                    output.name.as_str(),
                    "relevance_score" | "probabilities" | "scores"
                )
            }),
            chat_prompt: model.name().to_lowercase().contains("qwen")
                || model.dir.join("chat_template.jinja").exists(),
        })
    }
}

fn chat_prompt(query: &str, document: &str) -> String {
    format!(
        "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: {query}\n<Document>: {document}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
}

impl Adapter for Rerank {
    fn outputs(&self) -> Vec<String> {
        vec![self.output.clone()]
    }

    fn encode(&self, input: &TaskInput) -> Result<Encoded, AppError> {
        let TaskInput::Rerank {
            query,
            documents,
            truncate,
        } = input
        else {
            return Err(wrong_input());
        };
        let encodings = if self.chat_prompt {
            let prompts = documents
                .iter()
                .map(|document| chat_prompt(query, document))
                .collect();
            text::encode_batch::<String>(&self.tokenizer, prompts)?
        } else {
            let pairs = documents
                .iter()
                .map(|d| (query.as_str(), d.as_str()))
                .collect();
            text::encode_batch::<(&str, &str)>(&self.tokenizer, pairs)?
        };
        self.inputs.items(&encodings, *truncate)
    }

    fn decode(&self, _: &TaskInput, outputs: Vec<Outputs>) -> Result<TaskOutput, AppError> {
        let scores = outputs
            .into_iter()
            .map(|mut item| {
                let output = take(&mut item, &self.output)?;
                let value = output.floats()?.first().copied().ok_or_else(|| {
                    AppError::Inference("the reranker returned no score".to_string())
                })?;
                Ok(if self.is_probability {
                    value.clamp(0.0, 1.0)
                } else {
                    1.0 / (1.0 + (-value).exp())
                })
            })
            .collect::<Result<_, AppError>>()?;
        Ok(TaskOutput::Scores(scores))
    }
}
