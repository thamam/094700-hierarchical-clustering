import { createFileRoute } from "@tanstack/react-router";
import { MeansLab } from "@/components/means-lab";

export const Route = createFileRoute("/")({ component: Home });

function Home() {
  return <MeansLab />;
}
