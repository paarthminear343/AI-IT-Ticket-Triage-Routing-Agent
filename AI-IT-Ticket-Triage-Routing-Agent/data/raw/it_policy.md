# IT Support Policy

## Severity Levels

### Severity: Critical
A Critical incident means core business operations have stopped for multiple people, or a serious security threat is active right now.

Examples:
- Company-wide network outage — no one can access the internet or internal systems
- Production application or database is completely down
- Active security breach, ransomware, or confirmed malware spreading across machines
- Data loss in progress (e.g. accidental mass deletion currently running)

Impact: Multiple users or entire teams blocked. Revenue-generating systems affected.

### Severity: High
A High severity incident means a single employee (or small group) cannot perform their core job function, with no workaround available.

Examples:
- An employee's laptop won't boot and they have no backup device
- VPN is completely down for a remote employee with no alternate access
- A critical software license expired and blocks required work
- Employee is locked out of their primary work account (email, SSO) with no self-service reset available

Impact: One person or small group fully blocked. Work cannot continue via any workaround.

### Severity: Medium
A Medium severity incident means the employee is inconvenienced or partially blocked, but a workaround exists or the issue is not blocking all work.

Examples:
- A secondary application (not core to daily work) is malfunctioning
- Printer on one floor is offline, but other printers are available
- Non-critical software bug affecting one feature, not the whole tool
- Slow but functional network connection

Impact: Reduced productivity, but employee can continue working in some capacity.

### Severity: Low
A Low severity incident is cosmetic, a minor inconvenience, or a "nice to have" request with no operational impact.

Examples:
- Request to install a new non-essential software tool
- UI/display glitch that doesn't affect functionality
- General "how do I..." question about existing tools
- Request for optional hardware upgrade (e.g. second monitor)

Impact: No blocking effect on the employee's ability to work.

---

## Response & Resolution SLAs

| Severity | Response Time | Resolution Target |
|----------|---------------|--------------------|
| Critical | 15 minutes    | 2 hours            |
| High     | 1 hour        | 8 hours (same business day) |
| Medium   | 4 hours       | 2 business days    |
| Low      | 1 business day | 5 business days   |

Response Time = time until a human or automated system acknowledges the ticket.
Resolution Target = time until the issue is fully fixed and confirmed working by the employee.

---

## Escalation Rules

A ticket must be escalated to the next tier of support (or to a team lead) if any of the following are true:

- **SLA breach**: The resolution target for the ticket's severity has passed and the issue is still open.
- **Repeat issue**: The same employee has submitted 3 or more tickets for the same underlying issue within 30 days.
- **VIP user**: The ticket is submitted by an executive (C-level, VP) or a role explicitly marked business-critical (e.g. on-call incident commander). VIP tickets are escalated one severity level above their initial classification.
- **Security-flagged**: Any ticket classified under the Security category is automatically escalated to the Security team lead, regardless of severity, in addition to normal routing.
- **Scope creep**: The issue turns out to affect more users than initially reported (e.g. a "single laptop" issue turns out to be a network-wide outage) — re-classify severity and escalate immediately.

Escalated tickets must be acknowledged by a team lead within half the normal response time for that severity level.

---

## Category-Specific Severity Notes

These notes help judge severity within each ticket category. Use them alongside the general severity definitions above — they don't replace them.

### Network
- Full office/building outage → Critical
- Single employee's Wi-Fi or VPN down with no alternate access → High
- Intermittent slowness affecting one person → Medium
- Requests for guest Wi-Fi access → Low

### Hardware
- Multiple workstations down simultaneously (e.g. power issue on a floor) → Critical
- Single employee's primary device unusable, no loaner available → High
- Malfunctioning secondary peripheral (mouse, keyboard, webcam) → Medium
- New equipment requests, upgrades → Low

### Access-Account
- Company-wide SSO/authentication outage → Critical
- Individual locked out of primary work account with no self-service option → High
- Access request to a non-critical internal tool → Medium
- Password reset where self-service reset is available → Low

### Security
- Active breach, confirmed malware, phishing link already clicked and credentials entered → Critical
- Suspicious activity reported but not yet confirmed, lost/stolen device with company data → High
- Suspicious email reported before any action taken (no click, no credentials entered) → Medium
- General security awareness question → Low

### Software
- Core business application down for all users → Critical
- Application critical to one employee's role is completely non-functional → High
- Non-critical application bug or glitch → Medium
- Feature request or "how do I use this tool" question → Low

### Other
- Anything not clearly fitting the above categories defaults to Medium severity unless it clearly blocks a person's core work (then High) or affects multiple people/systems (then escalate toward Critical). Use general severity definitions as the deciding factor.