//! Closed questions answered from the logits of one pass ("System One").

mod d1;
mod gliclass;
mod openjev;
mod question;

pub use question::{validate_entry, Answer, NoulCriteria, Question};

use super::Adapter;
use crate::error::AppError;
use crate::model::Description;
use crate::task::DecisionContract;
use crate::tensor::GraphInfo;

/// Picks the contract: configured first, then the files beside the graph, then the graph.
pub fn build(model: &Description, graph: &GraphInfo) -> Result<Box<dyn Adapter>, AppError> {
    let configured = model
        .config
        .decision_contract
        .unwrap_or(DecisionContract::Auto);
    let gliclass = gliclass::load_calibration(&model.dir);
    let openjev = openjev::load_calibration(&model.dir);
    let contract = match configured {
        DecisionContract::Auto if gliclass.is_some() => DecisionContract::Gliclass,
        DecisionContract::Auto if d1::looks_like_d1(&model.dir) => DecisionContract::D1,
        DecisionContract::Auto => DecisionContract::OpenJev,
        other => other,
    };
    tracing::info!(model = %model.name(), %contract, "decision contract selected");
    match contract {
        DecisionContract::D1 => Ok(Box::new(d1::D1::new(model, graph)?)),
        DecisionContract::OpenJev | DecisionContract::Auto => {
            for input in ["marker_pos", "marker_mask", "qtype"] {
                if graph.input(input).is_none() {
                    return Err(AppError::Config(format!(
                        "Model '{}' has no '{input}' input, so it is not an OpenJev graph; set 'decision_contract' (gliclass, candidate_logits or d1)",
                        model.name()
                    )));
                }
            }
            Ok(Box::new(openjev::OpenJev::new(model, graph, openjev)?))
        }
        DecisionContract::Gliclass | DecisionContract::CandidateLogits => {
            Ok(Box::new(gliclass::Gliclass::new(model, graph, gliclass)?))
        }
        DecisionContract::TokenLogits => Err(AppError::Config(format!(
            "Model '{}': decision_contract 'token_logits' has no implementation",
            model.name()
        ))),
    }
}
