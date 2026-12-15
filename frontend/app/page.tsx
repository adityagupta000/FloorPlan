import { Header } from "@/components/header"
import { ProcessingWorkflow } from "@/components/processing-workflow"
import { Footer } from "@/components/footer"

export default function Home() {
  return (
    <div className="min-h-screen bg-background">
      <Header />
      <main className="workspace-main">
        <ProcessingWorkflow />
      </main>
      <Footer />
    </div>
  )
}
