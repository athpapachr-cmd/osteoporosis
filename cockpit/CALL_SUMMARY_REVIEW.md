# Call summary review indications

The clinician approved a read-only indication where a call's completed automatic summary suggests an unresolved matter but no corresponding Reception request is visible. The observed two calls had explicit source call IDs, unchecked call state and summaries with pending wording, while Reception's request projection contained neither. Their summaries are not proof of present booking status. Do not write, create, complete, restore or suppress any call, booking or task; do not make a provider/model call.

## Source and matching

Add a protected no-store Cockpit endpoint using Reception's existing fixed protected calls and requests endpoints. The calls projection is bounded to the source's available maximum of 200 calls, not all history. Fetch request snapshots around the call snapshot; if either is unavailable, ambiguous or changes during comparison, report unconfirmed coverage rather than assert there is no request. Validate the existing counts, identity and status contracts. Match only the original unique exact call identity (`todo_id` equals `td_` plus the original non-truncated call ID), not name/phone/time similarity. If identity cannot be verified, do not assert absence; report incomplete coverage. Include checked and unchecked calls in the available source and clearly label an already-checked call; the check does not prove that the underlying matter was resolved. Exclude calls already represented by any visible request, irrespective of request handled status. Reception omits checked calls older than today/yesterday from this source, so they cannot be screened. A request appearing after the comparison is possible, so label each match as provisional, not verified present-day status.

## Indication

Only completed Reception call narratives are inspected in-memory, bounded to 5,000 characters, including beyond the existing 700-character preview. Match clear Greek wording for unresolved/pending work or awaited response, excluding explicit no-pending statements; match conservatively and present as a text-derived indication, never as clinical fact or diagnosis. Preserve source wording in a bounded excerpt for review. No model is called and there is no claim of exhaustive semantic detection. A zero means no phrases matched the available, eligible calls, not that no unresolved matters exist. Record no new data or status.

Show a separate, unmistakably provisional indication in Secretary's attention list and My Day / alert dock, without changing request counters or handling controls. Provide the original-call-history navigation with no patient identifiers in the URL; do not add a checkbox, automatic closure or hide-on-click. On failed/ambiguous/incomplete source, show that the check could not be completed. Refresh under the existing session/abort and logout clearing behavior.

## Verification

Use synthetic actual-source projections and browser flows: the two observed narrative patterns; known request, handled call, unrelated/no-content and explicit no-pending text; duplicate/missing identity; request source failure or changed snapshot; partial source; logout; no write, no new record, no completed-state change. Verify desktop and split-width. Independent R2 pre-code and exact-head post-code review. Production validation is aggregate-only, read-only; rollback `ecfdcba`, Render `dep-dcq21f6k1f9s7386lsmg`.

Independent pre-code R2 PASS on `02391f3`, with aggregate-only actual-source evidence. Use the complete raw source call ID (never the 120-character projected/truncated ID) and raw completed narrative (up to 5,000 characters, never the existing 700-character preview) for matching and detection. Long valid source IDs may be compared without truncation if the source todo ID is the full exact `td_` + call ID; otherwise show incomplete coverage.

The independent review identified that excluding every checked call would go beyond the clinician’s approved condition. The affected design now includes available checked calls with their source status explicitly labelled; no request counts or source states change. Older checked calls outside the source snapshot remain unverified.
