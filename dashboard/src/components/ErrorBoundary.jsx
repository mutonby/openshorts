import { Component } from 'react';
import { reloadForChunkError, reportError } from '../lib/errorTracking';

// Around the whole app: a render that throws shows this instead of a blank page.
export default class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { failed: false, reloading: false };
  }

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidCatch(error, info) {
    if (reloadForChunkError(error)) this.setState({ reloading: true });
    else reportError('render', error, { componentStack: info?.componentStack });
  }

  render() {
    if (this.state.reloading) return null;
    if (!this.state.failed) return this.props.children;
    return (
      <div role="alert" className="min-h-screen bg-paper text-ink2 flex items-center justify-center p-6">
        <div className="max-w-md text-center space-y-4">
          <h1 className="font-display lowercase text-2xl sm:text-3xl text-ink">Something went wrong</h1>
          <p className="text-sm">This page stopped working. Reload it to carry on.</p>
          <button type="button" className="btn-primary" onClick={() => window.location.reload()}>Reload the page</button>
        </div>
      </div>
    );
  }
}
