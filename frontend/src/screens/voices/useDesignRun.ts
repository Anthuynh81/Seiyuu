import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";

import { useDesign, useJob } from "../../api/hooks";
import { isGone } from "./newVoice";

/** A design and the job making its takes, whether it was just started here or is being
    reopened. The job is remembered once seen: the design stops naming it the moment it ends,
    which is exactly when its failure has to be shown. */
export function useDesignRun(designId: string | null) {
  const qc = useQueryClient();
  const [followed, setFollowed] = useState<{ designId: string; jobId: string } | null>(null);
  const jobId = followed !== null && followed.designId === designId ? followed.jobId : null;
  const job = useJob(jobId);
  // a job that can't be read at all (its row is gone) isn't running
  const jobLive = jobId !== null && (job.data ? !job.data.is_terminal : !job.isError);
  const read = useDesign(designId, jobLive);
  // discarded meanwhile: the takes read before that are gone too
  const design = isGone(read.error) ? undefined : read.data;
  const namedJob = design?.live_job_id ?? null;
  useEffect(() => {
    if (designId && namedJob) setFollowed({ designId, jobId: namedJob });
  }, [designId, namedJob]);

  // the polling stops with the job, so fetch what it finished with
  const ended = job.data?.is_terminal === true;
  useEffect(() => {
    if (ended) void qc.invalidateQueries({ queryKey: ["designs"] });
  }, [ended, jobId, qc]);

  const live = jobId !== null ? jobLive : namedJob !== null;
  return {
    design,
    error: design ? null : read.error,
    live,
    progress: job.data?.progress_text ?? "",
    failed: job.data?.state === "failed" ? (job.data.error ?? "the design job failed") : null,
    canResume: design !== undefined && design.incomplete && !live && namedJob === null,
  };
}

export type DesignRun = ReturnType<typeof useDesignRun>;
