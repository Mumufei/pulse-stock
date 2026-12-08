ALTER TABLE public.stock_intel
    ADD COLUMN IF NOT EXISTS text_hash TEXT;

-- Backfill from the cleaned text. Existing duplicate source records are kept;
-- later duplicate rows get a stable salted legacy key so this migration does
-- not delete or rewrite any stored source content.
WITH fingerprints AS (
    SELECT id,
           stock_code,
           source,
           content_hash,
           md5(clean_content) AS clean_hash,
           row_number() OVER (
               PARTITION BY stock_code, source, md5(clean_content)
               ORDER BY fetched_at, id
           ) AS duplicate_rank
    FROM public.stock_intel
)
UPDATE public.stock_intel AS intel
SET text_hash = CASE
    WHEN fingerprints.duplicate_rank = 1 THEN fingerprints.clean_hash
    ELSE md5(fingerprints.clean_hash || ':' || fingerprints.content_hash)
END
FROM fingerprints
WHERE intel.id = fingerprints.id
  AND (intel.text_hash IS NULL OR intel.text_hash = '');

ALTER TABLE public.stock_intel
    ALTER COLUMN text_hash SET NOT NULL;

CREATE UNIQUE INDEX IF NOT EXISTS stock_intel_stock_source_text_hash_idx
    ON public.stock_intel (stock_code, source, text_hash);
