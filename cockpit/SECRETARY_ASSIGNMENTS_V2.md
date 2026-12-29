# Secretary assignments · shared presentation and fields

Approved: clinician requested category, priority and instructions on assignments, shared presentation in the relevant Cockpit areas, verification and installation. This extends the existing chart-task owner, not the telephone service. A local assignment does not imply delivery or execution.

## Record and writes

ChartEntry `task` remains the single authority for a chart assignment. An assignment is a task explicitly waiting on `Γραμματεία`; no patient association is inferred. Add optional structured `task_category`, `task_priority` and `instructions` fields, shown during creation and editable on existing open assignments through an append-only `task_update` event bound to that original task ID. Preserve the existing patient lock, chart snapshot version, request UUID idempotency and stale/conflict handling. Do not insert the new default fields into legacy payloads or change replay equality for old requests. Reject metadata on unrelated entry kinds and reject edits of completed, absent or foreign tasks. Metadata history remains in chart entries; views project the latest explicitly saved values. Legacy tasks with missing metadata remain unclassified/unset; do not infer them from prose.

Use the approved prototype's categories (appointment, results, referral, documents, surgery, message, medication, other) and priorities normal/high, with optional instructions. New explicit form choices are physician-entered; missing legacy values are labelled as missing. Existing completion `done` event remains the sole owner of completion; render its actual completion state and never synthesize an undo, delivery or outbound call.

## Shared reads and presentation

Add one protected, no-store aggregate read of chart-owned assignments, active and completed, projected from task/update/done entries and actual patient records; no separate store or name-based matching. Patient chart and patient registry remain existing owners/readers. Secretary, My Day/briefing/dock, and Obligations read that same projection and link through the existing guarded patient chart task view for editing and completion. Integrate with each screen's actual state and filters without creating a ClinicalPending record or invoking ClinicalPending mutation endpoints for a chart task. Keep clinical pending assigned to secretary distinct, with its existing responsibility/dependency semantics. Indicate the source and local/not-sent status. On chart Save/completion emit a refresh signal and re-read on return/focus; account for logout, stale responses, failed/partial sources and completed history. Preserve user input and existing source data; do not show zero for an unavailable source.

## Evidence

Use isolated synthetic records through the actual chart and protected projection APIs: new fields and legacy empty metadata; edit and completion across views; original task identity and one logical record; replay/version conflicts and another-patient isolation; no implicit completion or outbound delivery; failed source and session changes; actual Day, Secretary, chart and Obligations browser flows at desktop and narrow widths. Independent R2 review before implementation and after final code. Production verification is signed-in read-only; rollback to pre-change `4b141cd`, deploy `dep-dcq1afec6qcc73erk7p0`.
