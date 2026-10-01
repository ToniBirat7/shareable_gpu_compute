"use client";

import { useEffect } from "react";
import { mutate } from "swr";
import { adoptOperatorLink } from "@/lib/orchestrator";

/** Renders nothing. On arrival by the owner's link it keeps the token the
 *  link carried and asks every query again, since some of them were refused a
 *  moment ago for the lack of it. */
export function OperatorLink() {
  useEffect(() => {
    if (adoptOperatorLink()) void mutate(() => true);
  }, []);
  return null;
}
