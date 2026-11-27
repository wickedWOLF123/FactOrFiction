import { createBrowserRouter, RouterProvider } from 'react-router'
import { Layout } from './components/Layout'
import { CheckPage } from './pages/CheckPage'
import { HistoryPage } from './pages/HistoryPage'
import { HomePage } from './pages/HomePage'
import { NotFoundPage, RouteError } from './pages/NotFoundPage'
import { ReviewQueuePage } from './pages/ReviewQueuePage'

const router = createBrowserRouter([
  {
    path: '/',
    element: <Layout />,
    errorElement: <RouteError />,
    children: [
      { index: true, element: <HomePage /> },
      { path: 'checks/:id', element: <CheckPage /> },
      { path: 'review', element: <ReviewQueuePage /> },
      { path: 'history', element: <HistoryPage /> },
      { path: '*', element: <NotFoundPage /> },
    ],
  },
])

export default function App() {
  return <RouterProvider router={router} />
}
