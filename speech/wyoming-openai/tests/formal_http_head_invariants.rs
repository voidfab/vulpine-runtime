use openai_speech_shim::http::Response;
use tokio::io::BufReader;

#[tokio::test]
async fn formal_rejects_padded_whitespace_header_amplification() {
    let mut raw = b"HTTP/1.1 200 OK\r\n".to_vec();
    let pad = " ".repeat(4096);
    for _ in 0..20 {
        raw.extend_from_slice(format!("X-A: x{pad}\r\n").as_bytes());
    }
    raw.extend_from_slice(b"\r\n");
    let reader = BufReader::new(&raw[..]);
    let err = Response::read_head(reader).await.unwrap_err();
    assert!(err.to_string().contains("65536"), "unexpected err: {err}");
}

#[tokio::test]
async fn formal_rejects_ambiguous_te_and_cl_or_te_overwrite() {
    for raw in [
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 4\r\n\r\n",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: identity\r\n\r\n",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: identity\r\n\r\n",
    ] {
        let reader = BufReader::new(raw.as_bytes());
        assert!(
            Response::read_head(reader).await.is_err(),
            "should reject {raw:?}"
        );
    }
}

#[tokio::test]
async fn formal_rejects_padded_chunked_trailers_over_budget() {
    let mut raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n".to_vec();
    let pad = " ".repeat(4096);
    for _ in 0..20 {
        raw.extend_from_slice(format!("X-T: t{pad}\r\n").as_bytes());
    }
    raw.extend_from_slice(b"\r\n");
    let mut resp = Response::read_head(BufReader::new(&raw[..])).await.unwrap();
    let err = resp.next_piece().await.unwrap_err();
    assert!(err.to_string().contains("65536"), "unexpected err: {err}");
}
