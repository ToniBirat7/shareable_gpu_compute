/** `work`, run one at a time.
 *
 *  A call while a run is in flight asks for one more run after it, however
 *  many calls arrive, and `next` is called once a run ends with none asked
 *  for: that is where the caller schedules its next poll. Two runs at once
 *  each ended by scheduling a poll, and only the last was ever cleared, so
 *  every event that arrived during a fetch left one more loop polling for
 *  good (U13). */
export function oneAtATime(work: () => Promise<void>, next: () => void): () => Promise<void> {
  let running = false;
  let again = false;
  const run = async (): Promise<void> => {
    if (running) {
      again = true;
      return;
    }
    running = true;
    try {
      await work();
    } finally {
      running = false;
    }
    if (again) {
      again = false;
      return run();
    }
    next();
  };
  return run;
}
