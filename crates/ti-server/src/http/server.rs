use std::io::{BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use crate::tokenizer::json_escape;

use super::actor::EngineHandle;
use super::anthropic::handle_anthropic_messages;
use super::openai::handle_openai_chat;
use super::parser::{
    read_http_request, unix_secs, write_json_error, write_response, HttpParseError, HttpRequest,
};
use super::{MAX_CONNECTIONS, SOCKET_READ_TIMEOUT, SOCKET_WRITE_TIMEOUT};

struct ConnectionLimiter {
    active: AtomicUsize,
    max: usize,
}

struct ConnectionPermit {
    limiter: Arc<ConnectionLimiter>,
}

impl ConnectionLimiter {
    fn new(max: usize) -> Arc<Self> {
        assert!(max > 0, "max_connections must be > 0");
        Arc::new(Self {
            active: AtomicUsize::new(0),
            max,
        })
    }

    fn try_acquire(self: &Arc<Self>) -> Option<ConnectionPermit> {
        let mut cur = self.active.load(Ordering::Acquire);
        loop {
            if cur >= self.max {
                return None;
            }
            match self.active.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(ConnectionPermit {
                        limiter: Arc::clone(self),
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    fn wait_all_closed(&self) {
        const MAX_WAIT_ITERS: usize = 600;
        for _ in 0..MAX_WAIT_ITERS {
            if self.active.load(Ordering::Acquire) == 0 {
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }
}

impl Drop for ConnectionPermit {
    fn drop(&mut self) {
        let prev = self.limiter.active.fetch_sub(1, Ordering::AcqRel);
        assert!(prev > 0);
    }
}

pub fn serve(
    listener: TcpListener,
    engine: Arc<EngineHandle>,
    stop: Arc<AtomicBool>,
) -> Result<(), String> {
    serve_with_max_connections(listener, engine, stop, MAX_CONNECTIONS)
}

pub fn serve_with_max_connections(
    listener: TcpListener,
    engine: Arc<EngineHandle>,
    stop: Arc<AtomicBool>,
    max_connections: usize,
) -> Result<(), String> {
    assert!(max_connections > 0, "max_connections must be > 0");
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("set_nonblocking: {e}"))?;
    let limiter = ConnectionLimiter::new(max_connections);
    let mut conns: Vec<thread::JoinHandle<()>> = Vec::new();
    while !stop.load(Ordering::Relaxed) && !engine.shutdown_flag.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((mut stream, _peer)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(SOCKET_READ_TIMEOUT));
                let _ = stream.set_write_timeout(Some(SOCKET_WRITE_TIMEOUT));
                let Some(permit) = limiter.try_acquire() else {
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
                    let _ = write_json_error(
                        &mut stream,
                        "503 Service Unavailable",
                        "server saturated: max concurrent connections reached",
                        true,
                    );
                    continue;
                };
                let eng = Arc::clone(&engine);
                if let Ok(h) = thread::Builder::new()
                    .name("ti-http-conn".to_string())
                    .spawn(move || {
                        let _permit = permit;
                        handle_connection(stream, eng);
                    })
                {
                    conns.push(h);
                    conns.retain(|j| !j.is_finished());
                }
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                conns.retain(|j| !j.is_finished());
                thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                return Err(format!("accept error: {e}"));
            }
        }
    }
    for h in conns {
        let _ = h.join();
    }
    limiter.wait_all_closed();
    engine.shutdown();
    Ok(())
}

pub fn bind_and_run_background(
    addr: &str,
    engine: Arc<EngineHandle>,
    stop: Arc<AtomicBool>,
) -> Result<(std::net::SocketAddr, thread::JoinHandle<()>), String> {
    bind_and_run_background_with_limit(addr, engine, stop, MAX_CONNECTIONS)
}

pub fn bind_and_run_background_with_limit(
    addr: &str,
    engine: Arc<EngineHandle>,
    stop: Arc<AtomicBool>,
    max_connections: usize,
) -> Result<(std::net::SocketAddr, thread::JoinHandle<()>), String> {
    let listener = TcpListener::bind(addr).map_err(|e| format!("bind {addr}: {e}"))?;
    let local = listener
        .local_addr()
        .map_err(|e| format!("local_addr: {e}"))?;
    let h = thread::Builder::new()
        .name("ti-http-accept".to_string())
        .spawn(move || {
            let _ = serve_with_max_connections(listener, engine, stop, max_connections);
        })
        .map_err(|e| format!("spawn accept thread: {e}"))?;
    Ok((local, h))
}

enum ConnState {
    Reading,
    Dispatching(HttpRequest),
    Closing,
}

pub fn handle_http_stream<R: Read, W: Write>(
    reader: &mut BufReader<R>,
    writer: &mut W,
    engine: &EngineHandle,
) {
    let mut state = ConnState::Reading;
    loop {
        state = match state {
            ConnState::Reading => match read_http_request(reader) {
                Ok(Some(req)) => ConnState::Dispatching(req),
                Ok(None) | Err(HttpParseError::Io(_)) => ConnState::Closing,
                Err(err) => {
                    let _ = write_json_error(
                        writer,
                        err.status_line(),
                        &err.to_string(),
                        true,
                    );
                    ConnState::Closing
                }
            },
            ConnState::Dispatching(req) => {
                let keep_open = dispatch_request(&req, writer, engine);
                if keep_open && !req.close_conn {
                    ConnState::Reading
                } else {
                    ConnState::Closing
                }
            }
            ConnState::Closing => break,
        };
    }
}

fn handle_connection(stream: TcpStream, engine: Arc<EngineHandle>) {
    let mut writer = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };
    let mut reader = BufReader::new(stream);
    handle_http_stream(&mut reader, &mut writer, &engine);
}

pub fn dispatch_request_to_writer<W: Write>(
    req: &HttpRequest,
    w: &mut W,
    engine: &EngineHandle,
) -> bool {
    dispatch_request(req, w, engine)
}

fn dispatch_request<W: Write>(req: &HttpRequest, w: &mut W, engine: &EngineHandle) -> bool {
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            if engine.is_shutting_down() {
                return write_json_error(w, "503 Service Unavailable", "engine shutting down", true);
            }
            let body = format!(
                "{{\"status\":\"ok\",\"model\":{},\"loaded\":true,\"max_context\":{},\"vram_experts\":{},\"vram_bytes\":{}}}",
                json_escape(&engine.cfg.model_id),
                engine.cfg.max_context,
                engine.cfg.vram_experts_loaded,
                engine.cfg.total_vram_bytes,
            );
            write_response(w, "200 OK", "application/json", body.as_bytes(), req.close_conn)
        }
        ("GET", "/v1/models") => {
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{},\"owned_by\":\"tiberius-infer\",\"context_length\":{},\"max_model_len\":{}}}]}}",
                json_escape(&engine.cfg.model_id),
                unix_secs(),
                engine.cfg.max_context,
                engine.cfg.max_context,
            );
            write_response(w, "200 OK", "application/json", body.as_bytes(), req.close_conn)
        }
        ("GET", "/metrics") => {
            let text = engine.render_metrics();
            write_response(
                w,
                "200 OK",
                "text/plain; version=0.0.4",
                text.as_bytes(),
                req.close_conn,
            )
        }
        ("POST", "/v1/chat/completions") => handle_openai_chat(req, w, engine),
        ("POST", "/v1/messages") => handle_anthropic_messages(req, w, engine),
        _ => write_json_error(w, "404 Not Found", "not found", req.close_conn),
    }
}
