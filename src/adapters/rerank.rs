//! Query and document to a relevance score (cross-encoder).

use super::sequence::SequenceInputs;
use super::{take, wrong_input, Adapter, Encoded, TaskInput, TaskOutput};
use crate::error::AppError;
use crate::model::Description;
use crate::parts::text;
use crate::tensor::{GraphInfo, Outputs, Pad};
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
        let tokenizer = text::load_tokenizer(model.name(), model.tokenizer.as_deref())?;
        let mut inputs = SequenceInputs::new(model, graph);
        let chat_prompt = model.name().to_lowercase().contains("qwen")
            || model.dir.join("chat_template.jinja").exists();
        if chat_prompt {
            // The answer is what the model would say next, read at the last position.
            inputs.pad = Pad::Start;
            inputs.suffix = text::encode_batch(&tokenizer, vec![PROMPT_END])?[0].len();
        }
        Ok(Self {
            tokenizer,
            inputs,
            output: graph.pick_output(&["logits"])?,
            is_probability: graph.outputs.iter().any(|output| {
                matches!(
                    output.name.as_str(),
                    "relevance_score" | "probabilities" | "scores"
                )
            }),
            chat_prompt,
        })
    }
}

const PROMPT_END: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

fn chat_prompt(query: &str, document: &str) -> String {
    format!(
        "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: {query}\n<Document>: {document}{PROMPT_END}"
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
