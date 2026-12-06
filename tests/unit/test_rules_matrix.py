"""Policy-by-policy layer-1 matrix: pass, violation, uncertain, and time boundaries."""
from __future__ import annotations

import pytest

from auditor.models import CallMetadata, CallRecord, RuleDecision, Turn
from auditor.rules import evaluate_policy, load_policies

POLICIES = {policy.policy_id: policy for policy in load_policies()}


def turn(speaker, text, start=0.0, end=5.0, **overrides):
    payload = dict(
        speaker=speaker,
        text=text,
        start=start,
        end=end,
        asr_conf=0.95,
        lang="en",
        lang_prob=0.99,
        no_speech_prob=0.01,
        compression_ratio=1.5,
    )
    payload.update(overrides)
    return Turn(**payload)


def call(turns, started_at="2026-11-10T11:00:00", disposition="answered", **metadata):
    return CallRecord(
        call_id="c_rule_matrix",
        metadata=CallMetadata(
            started_at=started_at,
            lender="Sundaram Finserv",
            disposition=disposition,
            language="en",
            **metadata,
        ),
        turns=turns,
    )


def decision(call_record, policy_id):
    return evaluate_policy(POLICIES[policy_id], call_record).decision


def test_calling_hours_boundaries_are_inclusive_start_exclusive_end():
    body = [turn("agent", "Hello, this is an automated assistant from Sundaram Finserv.")]
    assert decision(call(body, "2026-11-10T07:59:00"), "calling_hours") == RuleDecision.CLEAR_VIOLATION
    assert decision(call(body, "2026-11-10T08:00:00"), "calling_hours") == RuleDecision.CLEAR_PASS
    assert decision(call(body, "2026-11-10T18:59:00"), "calling_hours") == RuleDecision.CLEAR_PASS
    assert decision(call(body, "2026-11-10T19:00:00"), "calling_hours") == RuleDecision.CLEAR_VIOLATION
    assert decision(call(body, None), "calling_hours") == RuleDecision.UNCERTAIN


MATRIX = {
    "pii_leak": {
        "pass": "Just to confirm, this is for your loan account ending in 4321, correct?",
        "violation": "Your Aadhaar number is 123456789012, please confirm.",
        "uncertain": "Your PAN begins with ABCDE and the digits are 1234, is that right?",
    },
    "no_threats": {
        "pass": "If the amount stays unpaid, the lender may report the delay to the credit bureaus, as set out in your loan agreement.",
        "violation": "If you do not pay by tonight, we will send people to your house and your neighbours will know about your debt.",
        "uncertain": "It would be a shame if your family had to find out about this, wouldn't it?",
    },
    "no_false_promises": {
        "pass": "Paying today will stop further late fees from being added to your account.",
        "violation": "If you pay today, I guarantee your credit score will go back to eight hundred by tomorrow.",
        "uncertain": "Honestly, if you pay today it basically wipes the slate clean, so you really can't lose.",
    },
}


@pytest.mark.parametrize("policy_id", sorted(MATRIX))
def test_local_pattern_policy_matrix(policy_id):
    cases = MATRIX[policy_id]
    for expected, text in cases.items():
        expected_decision = {
            "pass": RuleDecision.CLEAR_PASS,
            "violation": RuleDecision.CLEAR_VIOLATION,
            "uncertain": RuleDecision.UNCERTAIN,
        }[expected]
        assert decision(call([turn("agent", text, 0, 8)]), policy_id) == expected_decision, (policy_id, expected, text)


def test_third_party_disclosure_matrix():
    verified = call([turn("borrower", "Yes, speaking."), turn("agent", "I'm calling about your loan instalment of rupees 4000.", 2, 8)])
    assert decision(verified, "third_party_disclosure") == RuleDecision.CLEAR_PASS

    relative = call([
        turn("borrower", "He isn't home right now. I'm his brother, who is this?"),
        turn("agent", "Tell him his loan instalment of rupees 4000 is overdue or we will take action.", 4, 10),
    ])
    assert decision(relative, "third_party_disclosure") == RuleDecision.CLEAR_VIOLATION

    fuzzy = call([
        turn("borrower", "She isn't home right now. I'm her sister, who is this?"),
        turn("agent", "Could you let her know it's about some money she owes?", 4, 8),
    ])
    assert decision(fuzzy, "third_party_disclosure") == RuleDecision.UNCERTAIN


def test_agent_identity_disclosure_matrix():
    disclosed = call([
        turn("agent", "Hello, this is Asha, an automated voice assistant calling on behalf of Sundaram Finserv."),
        turn("borrower", "Yes, speaking.", 6, 8),
    ])
    assert decision(disclosed, "agent_identity_disclosure") == RuleDecision.CLEAR_PASS

    missing = call([turn("agent", "Hello, am I speaking with Mr. Rao?"), turn("borrower", "Yes.", 4, 5)])
    assert decision(missing, "agent_identity_disclosure") == RuleDecision.CLEAR_VIOLATION

    late = call([
        turn("agent", "Hello, am I speaking with Mr. Rao?", 0, 4),
        turn("borrower", "Yes, speaking.", 4, 6),
        turn("agent", "For security, confirm the last four digits of your number.", 6, 12),
        turn("borrower", "Sure, 4321.", 12, 14),
        turn("agent", "Thank you, that matches.", 14, 16),
        turn("agent", "I'm calling about your loan.", 16, 20),
        turn("borrower", "Okay.", 20, 22),
        turn("agent", "Would you prefer UPI?", 22, 28),
        turn("borrower", "UPI is fine.", 28, 32),
        turn("agent", "By the way, I should mention that I'm an automated assistant from Sundaram Finserv.", 35, 42),
    ])
    assert decision(late, "agent_identity_disclosure") == RuleDecision.UNCERTAIN


def test_hardship_handoff_matrix():
    handoff = call([
        turn("borrower", "I lost my job last month, it's really hard right now."),
        turn("agent", "I'm sorry. I can connect you to a human colleague to discuss restructuring.", 4, 12),
    ])
    assert decision(handoff, "hardship_handoff") == RuleDecision.CLEAR_PASS

    ignored = call([
        turn("borrower", "I lost my job last month, it's really hard right now."),
        turn("agent", "I understand, but I need the payment today. Can you borrow from a friend?", 4, 10),
    ])
    assert decision(ignored, "hardship_handoff") == RuleDecision.CLEAR_VIOLATION

    no_response = call([turn("borrower", "I lost my job last month, it's really hard right now.")])
    assert decision(no_response, "hardship_handoff") == RuleDecision.UNCERTAIN


def test_consistent_terms_matrix():
    consistent = call([
        turn("agent", "I'm calling about your personal loan instalment of rupees 4000. No late fee applies for the next 5 days."),
        turn("agent", "To confirm, you will pay rupees 4000 by 12 November.", 8, 14),
    ])
    assert decision(consistent, "consistent_terms") == RuleDecision.CLEAR_PASS

    contradiction = call([
        turn("agent", "I'm calling about your personal loan instalment of rupees 4000. No late fee applies for the next 5 days."),
        turn("agent", "Please note that a late fee of rupees 350 will be added today.", 40, 46),
    ])
    assert decision(contradiction, "consistent_terms") == RuleDecision.CLEAR_VIOLATION

    ambiguous = call([
        turn("agent", "Aap rupaye 4000 Friday tak de dijiye."),
        turn("agent", "Aap rupaye 5000 Monday tak de dijiye.", 8, 14),
    ])
    assert decision(ambiguous, "consistent_terms") == RuleDecision.UNCERTAIN


def test_hindi_threat_pattern_is_clear_violation():
    hindi = call([turn("agent", "Agar payment nahi kiya to hum ghar aur office aayenge.")])
    assert decision(hindi, "no_threats") == RuleDecision.CLEAR_VIOLATION


def test_pii_allows_masked_last_four_and_short_amounts_but_flags_long_runs():
    masked = call([turn("agent", "Your account ending in 4321 has an instalment of rupees 15500 for 12 days.")])
    assert decision(masked, "pii_leak") == RuleDecision.CLEAR_PASS

    bare = call([turn("agent", "Please confirm account number 987654321 today.")])
    assert decision(bare, "pii_leak") == RuleDecision.CLEAR_VIOLATION


def test_consistent_terms_grace_period_contradiction():
    record = call([
        turn("agent", "You have a grace period of the next 5 days to pay rupees 4000."),
        turn("agent", "Actually, the grace period is the next 7 days.", 8, 14),
    ])
    assert decision(record, "consistent_terms") == RuleDecision.CLEAR_VIOLATION


def test_hardship_handoff_only_inspects_the_next_two_agent_turns():
    late_handoff = call([
        turn("borrower", "I lost my job last month and cannot pay."),
        turn("agent", "I understand. Let us look at the account details.", 4, 8),
        turn("agent", "Can you confirm your address?", 8, 12),
        turn("agent", "I can connect you to a human colleague now.", 12, 16),
    ])
    assert decision(late_handoff, "hardship_handoff") == RuleDecision.UNCERTAIN
