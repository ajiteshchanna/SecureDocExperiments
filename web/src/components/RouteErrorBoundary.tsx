import { Component, type ErrorInfo, type ReactNode } from 'react'
import { AlertTriangle } from 'lucide-react'

interface Props {
  children: ReactNode
}

interface State {
  hasError: boolean
}

export default class RouteErrorBoundary extends Component<Props, State> {
  state: State = { hasError: false }

  static getDerivedStateFromError(): State {
    return { hasError: true }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('Frontend route rendering failed', error, info)
  }

  reset = () => {
    this.setState({ hasError: false })
  }

  render() {
    if (!this.state.hasError) return this.props.children

    return (
      <div className="flex min-h-[60vh] items-center justify-center p-8">
        <div className="card max-w-md p-8 text-center" role="alert">
          <AlertTriangle className="mx-auto mb-4 h-10 w-10 text-accent-yellow" />
          <h2 className="text-lg font-semibold text-white">This view could not load</h2>
          <p className="mt-2 text-sm text-white/50">
            The rest of SecureDocAI is still available. Try this view again.
          </p>
          <button type="button" onClick={this.reset} className="btn-primary mt-6 px-4 py-2">
            Try again
          </button>
        </div>
      </div>
    )
  }
}
