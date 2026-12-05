# Self-Service Troubleshooting Guide

## Purpose
This document contains common, well-understood IT issues that employees can often resolve themselves before a ticket needs human intervention. Each entry lists the issue, step-by-step self-service instructions, and clear conditions for when to stop trying and escalate to IT.

---

## Network

### Wi-Fi Not Connecting / Frequently Dropping

**Applies to:** Employee's laptop or device cannot connect to office Wi-Fi, or connection drops repeatedly.

**Try these steps, in order:**
1. Turn Wi-Fi off and back on from your device's network settings.
2. Forget the office Wi-Fi network, then reconnect and re-enter the password.
3. Restart your laptop completely (not sleep — full shutdown and power back on).
4. If using a laptop, move closer to the nearest office access point (usually mounted on the ceiling near common areas) and try connecting again.
5. Check if other employees nearby are also experiencing the issue — if yes, this is likely not device-specific; stop here and escalate.

**Escalate to IT (do not continue self-service) if:**
- Steps 1–4 do not resolve the issue after trying each once
- Multiple employees in the same area report the same problem at the same time
- The issue started immediately after a specific event (e.g. office move, network maintenance window) — this suggests an infrastructure issue, not a device issue

**Do NOT self-service if:** you suspect the Wi-Fi network itself has been compromised (e.g. you're prompted to enter credentials on an unfamiliar login page, or see an unrecognized network name mimicking the office network). Report this as a Security ticket immediately instead.

### VPN Won't Connect

**Applies to:** Remote employee cannot establish a VPN connection to internal company systems.

**Try these steps, in order:**
1. Confirm your regular internet connection works (try loading any website) before assuming VPN is the problem.
2. Fully quit the VPN client application (not just close the window) and reopen it.
3. Restart your laptop.
4. Check the company IT status page or #it-announcements channel for any known VPN outage.

**Escalate to IT (do not continue self-service) if:**
- Steps 1–3 don't resolve it and there's no announced outage
- You are unable to work and have no alternate way to access internal systems

---

## Hardware

### Laptop Running Very Slowly

**Applies to:** Laptop is functional but noticeably slow to open apps, load pages, or respond to input.

**Try these steps, in order:**
1. Check how many applications and browser tabs are currently open — close ones you're not actively using.
2. Restart your laptop completely.
3. Check available storage space (Settings → Storage) — if storage is nearly full, this is a common slowdown cause; delete large unused files or empty your downloads folder.
4. Check for pending OS or major software updates and install them if any are queued (updates sometimes fix performance regressions).

**Escalate to IT (do not continue self-service) if:**
- Slowness persists after a restart with minimal apps open and adequate storage
- The laptop is more than 3 years old and slowness has been gradual and worsening (may need hardware replacement, not a fix)

### External Monitor / Peripheral Not Detected

**Applies to:** Monitor, keyboard, mouse, or webcam not being recognized by the laptop.

**Try these steps, in order:**
1. Unplug the cable fully and reconnect it firmly at both ends.
2. If using a docking station or USB hub, try connecting the peripheral directly to the laptop instead, to rule out the hub as the problem.
3. Try a different cable or port if available.
4. Restart your laptop with the peripheral connected.

**Escalate to IT (do not continue self-service) if:**
- The peripheral still isn't detected after trying a different cable/port
- The peripheral works fine on a different laptop (confirms the issue is with your laptop, not the peripheral)

---

## Access-Account

### Forgot Password / Locked Out of Account

**Applies to:** Employee cannot log into their work account (email, internal tools, etc.) due to a forgotten or expired password.

**Try these steps, in order:**
1. Use the "Forgot Password" / self-service reset link on the login page.
2. Check your personal or backup email (if configured) for the reset link.
3. Confirm Caps Lock is off and you're not accidentally using an old password from memory.
4. If using single sign-on (SSO), confirm you're going through the correct company SSO portal, not a third-party login page.

**Escalate to IT (do not continue self-service) if:**
- Self-service reset link is not received within 10 minutes (check spam folder first)
- Account shows as "locked" rather than just requiring a password reset (this usually requires manual unlock by IT)
- You've been locked out after multiple failed attempts and the system indicates a security hold

**Do NOT self-service if:** you did not initiate the password reset yourself and received an unexpected "reset your password" email — this may indicate someone else is trying to access your account. Report as a Security ticket instead.

### Need Access to a Tool/System You Don't Currently Have

**Applies to:** Employee needs access to an internal tool, shared drive, or system for their role.

**There is no self-service access portal.** All access grants are provisioned by IT, and most also require data-owner or manager approval first. You cannot complete an access request yourself — this always becomes a ticket.

**Do this before raising the ticket, so it isn't sent back to you:**
1. Confirm with your manager that you're expected to have this access for your current role. Approval is required, and the request will be rejected without it.
2. Identify the specific tool, drive or system by name, and the level of access you need (read / edit / admin).

**Always raise a ticket for access requests.** Having your manager's approval already does not make the request self-serviceable — approval and provisioning are separate steps, and only IT can perform the second one. Flag urgency in the ticket if this is blocking a deadline.

---

## Security

**Note:** Security issues are intentionally NOT treated as self-service in most cases. When in doubt, escalate rather than attempt to resolve a security concern yourself — the cost of a missed real threat is much higher than the cost of an unnecessary ticket.

### Suspicious Email Received (Not Yet Clicked)

**Applies to:** Employee received an email that looks like phishing but has not clicked any links or entered any information.

**Try these steps, in order:**
1. Do not click any links, download attachments, or reply.
2. Use the "Report Phishing" button in your email client, if available.
3. Delete the email after reporting it.

**This is the full extent of self-service for this scenario.** No further self-service steps apply — reporting is the resolution, not a step toward escalation.

**Escalate to IT/Security immediately (skip self-service) if:**
- You already clicked a link or entered any credentials or personal information
- The email specifically threatens you, impersonates a company executive requesting urgent action, or references sensitive internal information (may indicate a targeted attack)
- You're unsure whether an email is legitimate and it involves a financial request (e.g. wire transfer, gift cards) — always verify through a separate channel, never self-resolve

### Unexpected Password Reset, MFA Prompt, or Login Alert

**Applies to:** Employee receives a password reset email, multi-factor prompt, or sign-in alert that they did not initiate themselves.

**This is not a self-service scenario, even though nothing has been clicked.**

This is deliberately treated differently from a generic suspicious email. A phishing email that lands in your inbox tells you only that your address is on a list. An *unsolicited password reset or login alert* tells you that someone already has your account identifier and is **actively attempting to access it right now**. Reporting and deleting the message does not address that — the account itself may need to be locked, active sessions revoked, and credentials rotated, and only IT can do those things.

**Do this immediately, then raise a ticket:**
1. Do not click any link in the message, including any "this wasn't me" link.
2. Do not use the message to reset your password. If you want to change it, go to the company SSO portal directly by typing the address yourself.
3. Raise a Security ticket so the account can be reviewed for unauthorised access attempts.

**Escalate to IT/Security in all cases — including when you have taken no action.** The absence of action on your side does not mean the absence of an attempt on someone else's.

### Lost or Stolen Device

**Applies to:** Company laptop or phone has been lost or stolen.

**This is not a self-service scenario.** Report to IT/Security immediately so the device can be remotely locked or wiped. Do not wait to see if the device turns up.

---

## Software

### Application Won't Open or Keeps Crashing

**Applies to:** A specific software application fails to launch or crashes shortly after opening.

**Try these steps, in order:**
1. Fully quit the application (check it's not still running in the background/task manager) and reopen it.
2. Restart your laptop.
3. Check if a software update is available for the application and install it.
4. Try opening a different file or document in the same application, to check if the issue is specific to one file.

**Escalate to IT (do not continue self-service) if:**
- The application still won't open after restart and update
- The crash happens consistently with a specific business-critical file needed for urgent work

### Software License Expired or "Not Licensed" Error

**Applies to:** Application shows a licensing error or has stopped working, citing an expired or missing license.

**Try these steps, in order:**
1. Confirm you're logged into the application with your correct company account/email, not a personal account.
2. Restart the application after confirming login.

**Escalate to IT (do not continue self-service) if:**
- The above doesn't resolve it — license issues usually require IT to reassign or renew a license and cannot be self-resolved further

---

## Other

### General "How Do I..." Questions

**Applies to:** Employee has a question about how to use an existing, working tool or system (not a malfunction).

**Try these steps, in order:**
1. Check the internal knowledge base or tool-specific help documentation, if available.
2. Ask in the relevant team Slack channel — often faster than a ticket for general how-to questions.

**Escalate to IT (do not continue self-service) if:**
- The question isn't answered by documentation and isn't something a teammate can help with
- The question actually reveals an underlying technical problem, not just a knowledge gap (e.g. "how do I fix this error" rather than "how do I use this feature")

### Uncategorized or Unclear Issues

**Applies to:** The issue doesn't clearly fit any category above.

There are no general self-service steps for unclear issues — attempting generic troubleshooting on an unclassified problem is more likely to waste time than help. Submit a ticket with as much detail as possible (what you were doing, what you expected, what happened instead) so it can be manually triaged.