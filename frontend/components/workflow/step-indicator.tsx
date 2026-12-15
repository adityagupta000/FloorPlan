"use client"

import { Check, Upload, Cpu, Box, Download } from "lucide-react"
import { cn } from "@/lib/utils"
import type { WorkflowStep } from "@/components/processing-workflow"

interface StepIndicatorProps {
  currentStep: WorkflowStep
}

const steps = [
  { number: 1, label: "Upload", icon: Upload },
  { number: 2, label: "Segment", icon: Cpu },
  { number: 3, label: "Generate", icon: Box },
  { number: 4, label: "Download", icon: Download },
]

export function StepIndicator({ currentStep }: StepIndicatorProps) {
  return (
    <nav aria-label="Conversion progress" className="workflow-progress">
      <ol>
        {steps.map((step, index) => {
          const isCompleted = currentStep > step.number
          const isCurrent = currentStep === step.number
          const Icon = step.icon

          return (
            <li key={step.number} aria-current={isCurrent ? "step" : undefined}>
              <div className="workflow-step">
                <div
                  className={cn(
                    "workflow-step-icon",
                    isCompleted && "is-complete",
                    isCurrent && "is-current",
                  )}
                >
                  {isCompleted ? <Check className="w-5 h-5" /> : <Icon className="w-5 h-5" />}
                </div>
                <span
                  className={cn(
                    "workflow-step-label",
                    isCurrent && "is-current",
                  )}
                >
                  {step.label}
                </span>
              </div>

              {/* Connector Line */}
              {index < steps.length - 1 && (
                <div
                  className={cn(
                    "workflow-step-line",
                    currentStep > step.number && "is-complete",
                  )}
                />
              )}
            </li>
          )
        })}
      </ol>
    </nav>
  )
}
