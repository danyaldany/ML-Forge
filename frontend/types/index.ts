export type ActivityNote = { id: string; text: string; at: string };

/** Browser-local state: only activity notes live here (there is no backend
 * activity endpoint). Projects, datasets, experiments and models are read
 * from the backend API — see the Overview page. */
export type AppState = {
  activities: ActivityNote[];
};

export const emptyState: AppState = { activities: [] };
