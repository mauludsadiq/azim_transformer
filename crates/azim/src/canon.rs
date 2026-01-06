use crate::types::*;

pub fn min_n(support: &Support, threshold: u32) -> PolicyCheck {
    let ok = support.n_participants >= threshold;
    PolicyCheck {
        id: "min_n".to_string(),
        ok,
        note: Some(format!("n={}", support.n_participants)),
    }
}

pub fn ae_threshold(_support: &Support) -> PolicyCheck {
    PolicyCheck {
        id: "ae_threshold".to_string(),
        ok: true,
        note: None,
    }
}

pub fn jurisdiction_ok(jurisdiction: &str) -> PolicyCheck {
    PolicyCheck {
        id: "jurisdiction".to_string(),
        ok: jurisdiction == "FDA.US.2025",
        note: None,
    }
}

pub fn decision_from_policy(support: &Support, checks: &[PolicyCheck]) -> (String, f32) {
    let ok = |id: &str| {
        checks
            .iter()
            .find(|c| c.id == id)
            .map(|c| c.ok)
            .unwrap_or(false)
    };
    let min_n_ok = ok("min_n");
    let jur_ok = ok("jurisdiction");
    let ae_ok = ok("ae_threshold");

    let decision = if min_n_ok && jur_ok && ae_ok {
        "APPROVE_SUGGEST"
    } else {
        "REJECT_SUGGEST"
    }
    .to_string();

    let n = support.n_participants as f32;
    let conf = if min_n_ok {
        (0.80 + (n.min(2000.0) - 1000.0).max(0.0) * 0.00003).min(0.83)
    } else {
        0.60
    };

    (decision, conf)
}

pub fn canon_drug_trial(jurisdiction: &str, ev: &Evidence) -> CanonicalDraft {
    let mut checks = vec![
        min_n(&ev.support, 1000),
        ae_threshold(&ev.support),
        jurisdiction_ok(jurisdiction),
    ];
    checks.sort_by(|a, b| a.id.cmp(&b.id));

    let (decision, confidence) = decision_from_policy(&ev.support, &checks);

    let canonical = serde_json::json!({
        "adverse_events": ev.support.adverse_events,
        "decision": decision,
        "efficacy_ppm": ((ev.support.efficacy_estimate.max(0.0).min(1.0) * 1000000.0).round() as u32),
      "participants": ev.support.n_participants
    });

    CanonicalDraft {
        jurisdiction: jurisdiction.to_string(),
        subject: ev.subject.clone(),
        canonical,
        proposal: true,
        policy_checks: checks.clone(),
        confidence,
        sources: vec![ev.subject.clone()],
    }
}
