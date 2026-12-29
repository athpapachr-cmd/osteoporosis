# Secretary Studio v1 · implementation design

Approved reference: `Secretary-Review/Secretary-Studio-v1.html` and the clinician's Secretary redesign specification. Implement the clinician-facing `?view=secretary` in the existing Clinical Day owner, retaining Cockpit navigation and actual source records.

Reception requests remain the sole owner of their handled state. Reuse its existing guarded read, handled receipt, undo, call, details, retry and request-tool flows. A request appears once even when it has multiple source categories; category counts use the same filtered records. Unknown handled state remains visibly unknown and cannot be changed through a checkbox. Never identify patients through name or phone similarity. Keep source priority distinct from the clinician's browser-local colour.

Patient chart tasks remain chart-owned. Display only actual active tasks explicitly assigned to Γραμματεία from the registry; open the existing patient chart task editor for creation and action. Label them as locally recorded and not sent to the telephone service. Preserve existing chart concurrency and identity controls; no new parallel task store, provider calls, LiveKit or booking changes.

Independent review identified two necessary refinements: expose the existing ClinicalPending responsible_role separately from its external dependency actor, and include explicitly secretary-owned pending items without conflating them with chart-entry waiting. Re-read the registry after returning from the chart, including error handling, to prevent stale displayed status. The existing dock must be attached and updated in this view. Full call history remains owned by the existing calls view.

Use the approved compact alert grid and responsive single- or two-column workspace; persist only the side-panel display preference in the browser. Alert acknowledgement and snooze are session-local presentation choices, never completion, and must be clearly labelled. Provide combined status, category, date, callback, search and sort controls. Reuse real history and existing detail dialog, including available source narrative and retry. Show unavailability and source-specific observation times. Never display demo data in production.

Current source limitations must be reported honestly: task registry lacks separate category, priority, instruction and completed-task history fields; callback reminder is browser-local and today-only and is not an authoritative attempt log; chart linkage cannot be inferred. Future work can extend the actual owners instead of inventing records.

Verify actual connected flows with synthetic fixture data, including completion and undo, multi-category counts, unavailable/unknown states, narrow and wide layouts, and preservation of the chart owner and global navigation. Independent review before and after the change. Production validation is read-only and deploy only after checks; retain previous release for rollback.
