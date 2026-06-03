/**
 * App Component
 * ===============
 * Root application component with routing setup.
 * Includes Navbar and page routes.
 */

import { Routes, Route } from 'react-router-dom';
import Navbar from './components/Navbar';
import Landing from './pages/Landing';
import Detect from './pages/Detect';

function App() {
  return (
    <div className="app">
      <Navbar />
      <main>
        <Routes>
          <Route path="/" element={<Landing />} />
          <Route path="/detect" element={<Detect />} />
        </Routes>
      </main>
    </div>
  );
}

export default App;
