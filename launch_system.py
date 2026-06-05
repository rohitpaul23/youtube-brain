import subprocess
import sys
import threading
import os
import signal
import time

def run_backend():
    print("[BOSS] Starting Backend API...")
    # Run the backend using the same Python executable
    return subprocess.Popen(
        [sys.executable, "api/main.py"],
        cwd=os.path.join(os.path.dirname(__file__), "backend"),
        stdout=sys.stdout,
        stderr=sys.stderr
    )

def run_frontend():
    print("[BOSS] Starting Frontend UI...")
    # Use npm on unix, npm.cmd on windows
    npm = "npm.cmd" if os.name == "nt" else "npm"
    return subprocess.Popen(
        [npm, "run", "dev"],
        cwd=os.path.join(os.path.dirname(__file__), "frontend"),
        stdout=sys.stdout,
        stderr=sys.stderr
    )

def main():
    print("="*50)
    print("🚀 THE BOSS: Launching YouTube Brain System")
    print("="*50)
    
    backend = run_backend()
    
    # Wait a tiny bit to let backend start listening
    time.sleep(1)
    
    frontend = run_frontend()

    print("="*50)
    print("✅ System launched successfully!")
    print("👉 Frontend available at: http://localhost:5173 (or 5174/5175 if port taken)")
    print("👉 Backend API running at: http://localhost:8000")
    print("Press CTRL+C to stop both processes.")
    print("="*50)

    def signal_handler(sig, frame):
        print("\n[BOSS] Shutting down processes...")
        backend.terminate()
        frontend.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)

    try:
        backend.wait()
        frontend.wait()
    except KeyboardInterrupt:
        signal_handler(signal.SIGINT, None)

if __name__ == "__main__":
    main()
