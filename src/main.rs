mod operations;

use actix_files as fs;
use actix_web::{web, App, HttpResponse, HttpServer, Responder};
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
struct MatrixInput {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct UnaryRequest {
    matrix: MatrixInput,
    operation: String,
    scalar: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct BinaryRequest {
    matrix_a: MatrixInput,
    matrix_b: MatrixInput,
    operation: String,
}

#[derive(Debug, Deserialize)]
struct TensorInput {
    shape: Vec<usize>,
    data: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct TensorUnaryRequest {
    tensor: TensorInput,
    operation: String,
    scalar: Option<f64>,
    axis: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct TensorBinaryRequest {
    tensor_a: TensorInput,
    tensor_b: TensorInput,
    operation: String,
}

#[derive(Debug, Serialize)]
struct MatrixResponse {
    rows: usize,
    cols: usize,
    data: Vec<Vec<f64>>,
    scalar_result: Option<f64>,
    error: Option<String>,
}

#[derive(Debug, Serialize)]
struct TensorResponse {
    shape: Vec<usize>,
    data: Vec<f64>,
    scalar_result: Option<f64>,
    error: Option<String>,
}

async fn index() -> impl Responder {
    HttpResponse::Ok()
        .content_type("text/html; charset=utf-8")
        .body(include_str!("../static/index.html"))
}

async fn matrix_unary(req: web::Json<UnaryRequest>) -> impl Responder {
    let result = operations::matrix_unary_op(&req.matrix, &req.operation, req.scalar);
    HttpResponse::Ok().json(result)
}

async fn matrix_binary(req: web::Json<BinaryRequest>) -> impl Responder {
    let result = operations::matrix_binary_op(&req.matrix_a, &req.matrix_b, &req.operation);
    HttpResponse::Ok().json(result)
}

async fn tensor_unary(req: web::Json<TensorUnaryRequest>) -> impl Responder {
    let result = operations::tensor_unary_op(&req.tensor, &req.operation, req.scalar, req.axis);
    HttpResponse::Ok().json(result)
}

async fn tensor_binary(req: web::Json<TensorBinaryRequest>) -> impl Responder {
    let result = operations::tensor_binary_op(&req.tensor_a, &req.tensor_b, &req.operation);
    HttpResponse::Ok().json(result)
}

#[actix_web::main]
async fn main() -> std::io::Result<()> {
    println!("Starting server at http://127.0.0.1:8080");
    HttpServer::new(|| {
        App::new()
            .route("/", web::get().to(index))
            .route("/api/matrix/unary", web::post().to(matrix_unary))
            .route("/api/matrix/binary", web::post().to(matrix_binary))
            .route("/api/tensor/unary", web::post().to(tensor_unary))
            .route("/api/tensor/binary", web::post().to(tensor_binary))
            .service(fs::Files::new("/static", "./static").show_files_listing())
    })
    .bind("127.0.0.1:8080")?
    .run()
    .await
}
