# IT Routing Rules

## Purpose
This document maps a ticket's **category** and **severity** to the team responsible for handling it, the notification channel, and any special handling instructions. This is used by the Decide node to determine where an unresolved ticket should be routed.

---

## Routing Table: Network

| Severity | Team | Channel | Notes |
|----------|------|---------|-------|
| Critical | Network Infrastructure Team | #network-incidents (page on-call) | Trigger incident response protocol |
| High     | Network Infrastructure Team | #network-support | Standard high-priority queue |
| Medium   | Network Support Tier 1 | #it-helpdesk | Standard queue |
| Low      | Network Support Tier 1 | #it-helpdesk | Standard queue, no urgency flag |

## Routing Table: Hardware

| Severity | Team | Channel | Notes |
|----------|------|---------|-------|
| Critical | IT Operations Team | #it-incidents (page on-call) | Check for facilities/power correlation |
| High     | Hardware Support Team | #hardware-support | Offer loaner device if available |
| Medium   | Hardware Support Team | #it-helpdesk | Standard queue |
| Low      | Procurement / Asset Management | #it-requests | Not urgent, batch process |

## Routing Table: Access-Account

| Severity | Team | Channel | Notes |
|----------|------|---------|-------|
| Critical | Identity & Access Team | #security-incidents (page on-call) | Company-wide auth outage — treat as security-adjacent |
| High     | Identity & Access Team | #access-support | Verify employee identity before granting access |
| Medium   | IT Helpdesk | #it-helpdesk | Standard access request queue |
| Low      | IT Helpdesk | #it-helpdesk | Self-service reset should be offered first |

## Routing Table: Security

| Severity | Team | Channel | Notes |
|----------|------|---------|-------|
| Critical | Security Incident Response Team | #security-incidents (page on-call, immediate) | Also notify Security team lead directly per escalation rules |
| High     | Security Team | #security-support | Notify Security team lead within 1 hour |
| Medium   | Security Team | #security-support | Standard queue |
| Low      | Security Team | #security-awareness | Informational, no urgent action needed |

**Note:** Per escalation rules in `it_policy.md`, ALL Security category tickets are automatically escalated to the Security team lead regardless of severity — this routing table defines the primary team, but the escalation still applies on top of it.

## Routing Table: Software

| Severity | Team | Channel | Notes |
|----------|------|---------|-------|
| Critical | Application Support Team | #app-incidents (page on-call) | Check if outage affects multiple applications |
| High     | Application Support Team | #app-support | Identify which specific application/tool |
| Medium   | IT Helpdesk | #it-helpdesk | Standard queue |
| Low      | IT Helpdesk | #it-requests | Feature requests go to product backlog, not support queue |

## Routing Table: Other

| Severity | Team | Channel | Notes |
|----------|------|---------|-------|
| Critical | IT Operations Team | #it-incidents (page on-call) | Manually triage — category unclear, treat cautiously |
| High     | IT Helpdesk (Tier 2) | #it-helpdesk | Manual review recommended before final routing |
| Medium   | IT Helpdesk | #it-helpdesk | Standard queue |
| Low      | IT Helpdesk | #it-requests | Standard queue |

---

## General Routing Notes

- **VIP escalation**: If the ticket is flagged as VIP (per `it_policy.md` escalation rules), route to the same team as normal, but use the on-call/paging channel instead of the standard channel, regardless of severity.
- **Multi-category tickets**: If a ticket genuinely spans two categories (e.g. a Security issue caused by a Software vulnerability), route to the higher-severity category's team as primary, and mention the secondary category in the ticket summary for context.
- **Unmatched category**: If Classify outputs a category not in this table, default to the "Other" routing table and flag the ticket for manual review.