-- Operator only. Run as one transaction, on one connection with stop-on-error.
-- A failed precondition or postcondition raises division by zero and aborts
-- the transaction. Plain SQL for the Aiven editor (no procedure splitting).
BEGIN;
SET LOCAL lock_timeout = '3s';
SET LOCAL statement_timeout = '20s';
SET LOCAL search_path = pg_catalog, public;

SELECT 1 / CASE WHEN
    current_database() = 'osteoporosis' AND current_user = 'avnadmin'
    AND EXISTS (SELECT FROM pg_roles WHERE rolname = 'cockpit_app' AND rolcanlogin
        AND NOT rolsuper AND NOT rolcreatedb AND NOT rolcreaterole
        AND NOT rolreplication AND NOT rolbypassrls)
    AND has_schema_privilege('cockpit_app','public','USAGE')
    AND NOT has_schema_privilege('cockpit_app','public','CREATE')
    AND to_regclass('public.clinical_chart_entries_v2') IS NULL
    AND NOT EXISTS (
        SELECT FROM (VALUES ('public.clinical_patients'), ('public.clinical_encounters'),
                            ('public.clinical_lab_snapshots')) AS required(rel)
        WHERE NOT has_table_privilege('cockpit_app',rel,'SELECT')
           OR NOT has_any_column_privilege('cockpit_app',rel,'UPDATE'))
    THEN 1 ELSE 0 END AS qualified_operator_and_existing_permissions;

CREATE TABLE public.clinical_chart_entries_v2 (
    id VARCHAR PRIMARY KEY,
    patient_id VARCHAR NOT NULL,
    base_version VARCHAR NOT NULL,
    actor VARCHAR NOT NULL,
    body JSON NOT NULL,
    created_at TIMESTAMP WITHOUT TIME ZONE NOT NULL,
    UNIQUE (patient_id, base_version)
);
CREATE INDEX ix_clinical_chart_entries_v2_patient_id
    ON public.clinical_chart_entries_v2 (patient_id);
REVOKE ALL ON TABLE public.clinical_chart_entries_v2 FROM PUBLIC, cockpit_app;
GRANT SELECT, INSERT ON TABLE public.clinical_chart_entries_v2 TO cockpit_app;

SELECT 1 / CASE WHEN
    NOT EXISTS (SELECT FROM public.clinical_chart_entries_v2)
    AND has_table_privilege('cockpit_app',c.oid,'SELECT')
    AND has_table_privilege('cockpit_app',c.oid,'INSERT')
    AND NOT has_table_privilege('cockpit_app',c.oid,'UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER')
    AND NOT has_schema_privilege('cockpit_app','public','CREATE')
    AND NOT EXISTS (SELECT FROM aclexplode(c.relacl) a WHERE a.grantee <> c.relowner
        AND (a.grantee <> 'cockpit_app'::regrole OR a.is_grantable
             OR a.privilege_type NOT IN ('SELECT','INSERT')))
    AND EXISTS (SELECT FROM pg_constraint WHERE conrelid=c.oid AND contype='p' AND conkey=ARRAY[1]::smallint[])
    AND EXISTS (SELECT FROM pg_constraint WHERE conrelid=c.oid AND contype='u' AND conkey=ARRAY[2,3]::smallint[])
    AND EXISTS (SELECT FROM pg_index WHERE indrelid=c.oid AND indisvalid
        AND indexrelid='public.ix_clinical_chart_entries_v2_patient_id'::regclass AND indkey='2'::int2vector)
    THEN 1 ELSE 0 END AS empty_table_and_scoped_access
FROM pg_class c WHERE c.oid='public.clinical_chart_entries_v2'::regclass;
COMMIT;
