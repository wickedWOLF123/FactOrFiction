import { CircleHelp } from 'lucide-react'
import { isRouteErrorResponse, useRouteError } from 'react-router'
import { ButtonLink, EmptyState } from '../components/ui'

export function NotFoundPage() {
  return (
    <EmptyState icon={CircleHelp} title="Page not found" action={<ButtonLink to="/" variant="primary">Check a message</ButtonLink>}>
      This page does not exist.
    </EmptyState>
  )
}

export function RouteError() {
  const error = useRouteError()
  const message = isRouteErrorResponse(error) ? `${error.status} ${error.statusText}` : error instanceof Error ? error.message : String(error)
  return (
    <div className="mx-auto max-w-xl px-4 py-16">
      <EmptyState icon={CircleHelp} title="Something went wrong" action={<ButtonLink to="/" variant="primary">Back to the start</ButtonLink>}>
        <code className="text-sm">{message}</code>
      </EmptyState>
    </div>
  )
}
