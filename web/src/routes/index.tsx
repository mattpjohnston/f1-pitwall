import { createFileRoute } from "@tanstack/solid-router";
import { PitWallWorkspace } from "../components/PitWallWorkspace";

export const Route = createFileRoute("/")({
  component: () => <PitWallWorkspace />,
});
