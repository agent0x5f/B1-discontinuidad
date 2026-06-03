#include <iostream>
#include <filesystem>
#include <vector>
#include <queue>
#include <opencv2/opencv.hpp>
//7.5: Detección de punto
//7.6: Detección de líneas (0°, 45°, 90°, 135°)
//7.7: Detección y encadenado de bordes (magnitud y dirección gradiente
//11: Hough(líneas)
namespace fs = std::filesystem;

struct Pixel {
    int y, x;
};

cv::Mat cargarImagen(const std::string& ruta) {
    return cv::imread(ruta, cv::IMREAD_COLOR);
}

//aplica aplica un kernel a la imagen
//umbral es usado para la binarización
cv::Mat aplicarConvolucion(const cv::Mat& src, const cv::Mat& kernel, bool absoluto, int umbral) {
    cv::Mat dst = cv::Mat::zeros(src.size(), CV_8U);
    int offset_y = kernel.rows / 2;
    int offset_x = kernel.cols / 2;
    for (int y = offset_y; y < src.rows - offset_y; ++y) {
        for (int x = offset_x; x < src.cols - offset_x; ++x) {
            float suma = 0.0f;
            for (int ky = -offset_y; ky <= offset_y; ++ky) {
                for (int kx = -offset_x; kx <= offset_x; ++kx) {
                    suma += src.at<uchar>(y + ky, x + kx) * kernel.at<float>(ky + offset_y, kx + offset_x);
                }
            }
            if (absoluto) suma = std::abs(suma);
            dst.at<uchar>(y, x) = (suma >= umbral) ? 255 : 0;
        }
    }
    return dst;
}

//conservamos los negativos para poder usar el arcotangente
cv::Mat convolucionDerivativa(const cv::Mat& src, const cv::Mat& kernel) {
    cv::Mat dst = cv::Mat::zeros(src.size(), CV_32F);
    int offset_y = kernel.rows / 2;
    int offset_x = kernel.cols / 2;
    for (int y = offset_y; y < src.rows - offset_y; ++y) {
        for (int x = offset_x; x < src.cols - offset_x; ++x) {
            float suma = 0.0f;
            for (int ky = -offset_y; ky <= offset_y; ++ky) {
                for (int kx = -offset_x; kx <= offset_x; ++kx) {
                    suma += src.at<uchar>(y + ky, x + kx) * kernel.at<float>(ky + offset_y, kx + offset_x);
                }
            }
            dst.at<float>(y, x) = suma;
        }
    }
    return dst;
}

//generamos las mascaras para cada una de las 4 tipos de lineas
//luego tomamos el pixel que brilló mas de los 4 para armar la mascara final
void ejecutarDeteccionLineas(const cv::Mat& imgColor) {
    int umbral = 128;  //para descartar ruido
    std::cout << "Iniciando Deteccion de Lineas Direccionales..." << std::endl;
    cv::Mat img;
    cv::cvtColor(imgColor, img, cv::COLOR_BGR2GRAY);

    cv::Mat l0 = (cv::Mat_<float>(3, 3) << -1, -1, -1, 2, 2, 2, -1, -1, -1);
    cv::Mat l45 = (cv::Mat_<float>(3, 3) << -1, -1, 2, -1, 2, -1, 2, -1, -1);
    cv::Mat l90 = (cv::Mat_<float>(3, 3) << -1, 2, -1, -1, 2, -1, -1, 2, -1);
    cv::Mat l135 = (cv::Mat_<float>(3, 3) << 2, -1, -1, -1, 2, -1, -1, -1, 2);

    cv::Mat linea_0 = aplicarConvolucion(img, l0, true, umbral);
    cv::Mat linea_45 = aplicarConvolucion(img, l45, true, umbral);
    cv::Mat linea_90 = aplicarConvolucion(img, l90, true, umbral);
    cv::Mat linea_135 = aplicarConvolucion(img, l135, true, umbral);

    cv::Mat max1, max2, resultadoFinal;
    cv::max(linea_0, linea_45, max1);
    cv::max(linea_90, linea_135, max2);
    cv::max(max1, max2, resultadoFinal);

    cv::imwrite("a_lineas_output.jpg", resultadoFinal);
    std::cout << "-> Archivo generado: 'a_lineas_output.jpg'" << std::endl;
}

//usamos a sobel para ambos ejes
//calculamos la magnitud y la dirección del borde
cv::Mat ejecutarEncadenadoBordes(const cv::Mat& imgColor) {
    float umbralBase = 70.0f; //para descartar ruido
    float T_mag = 150.0f; //para la conexicion entre similares
    float A_ang = 30.0f;

    std::cout << "Iniciando Encadenado de Bordes (Sobel)..." << std::endl;
    cv::Mat img;
    cv::cvtColor(imgColor, img, cv::COLOR_BGR2GRAY);

    cv::Mat kX = (cv::Mat_<float>(3, 3) << -1, 0, 1, -2, 0, 2, -1, 0, 1);
    cv::Mat kY = (cv::Mat_<float>(3, 3) << -1, -2, -1, 0, 0, 0, 1, 2, 1);

    cv::Mat gradX = convolucionDerivativa(img, kX);
    cv::Mat gradY = convolucionDerivativa(img, kY);

    cv::Mat magnitud = cv::Mat::zeros(img.size(), CV_32F);
    cv::Mat direccion = cv::Mat::zeros(img.size(), CV_32F);

    
    for (int y = 0; y < img.rows; ++y) {
        for (int x = 0; x < img.cols; ++x) {
            float gx = gradX.at<float>(y, x);
            float gy = gradY.at<float>(y, x);
            magnitud.at<float>(y, x) = std::abs(gx) + std::abs(gy);

            float angle = std::atan2(gy, gx) * 180.0f / CV_PI;
            if (angle < 0.0f) angle += 180.0f;
            direccion.at<float>(y, x) = angle;
        }
    }

    cv::Mat visitado = cv::Mat::zeros(img.size(), CV_8U);
    cv::Mat resultado = cv::Mat::zeros(img.size(), CV_8U);

    int vecinosY[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    int vecinosX[8] = {-1, 0, 1, -1, 1, -1, 0, 1};

    for (int y = 1; y < img.rows - 1; ++y) {
        for (int x = 1; x < img.cols - 1; ++x) {
            if (magnitud.at<float>(y, x) >= umbralBase && visitado.at<uchar>(y, x) == 0) {
                std::vector<Pixel> cadena;
                std::queue<Pixel> cola;
                cola.push({y, x});
                visitado.at<uchar>(y, x) = 1;

                while (!cola.empty()) {
                    Pixel actual = cola.front();
                    cola.pop();
                    cadena.push_back(actual);

                    float magActual = magnitud.at<float>(actual.y, actual.x);
                    float dirActual = direccion.at<float>(actual.y, actual.x);

                    for (int i = 0; i < 8; ++i) {
                        int ny = actual.y + vecinosY[i];
                        int nx = actual.x + vecinosX[i];

                        if (ny >= 0 && ny < img.rows && nx >= 0 && nx < img.cols) {
                            if (visitado.at<uchar>(ny, nx) == 0 && magnitud.at<float>(ny, nx) >= umbralBase) {
                                float magVecino = magnitud.at<float>(ny, nx);
                                float dirVecino = direccion.at<float>(ny, nx);

                                float diffMag = std::abs(magActual - magVecino);
                                float diffAng = std::abs(dirActual - dirVecino);
                                if (diffAng > 90.0f) diffAng = 180.0f - diffAng;

                                if (diffMag <= T_mag && diffAng <= A_ang) {
                                    cola.push({ny, nx});
                                    visitado.at<uchar>(ny, nx) = 1;
                                }
                            }
                        }
                    }
                }
                if (cadena.size() >= 5) {
                    for (const auto& p : cadena) resultado.at<uchar>(p.y, p.x) = 255;
                }
            }
        }
    }

    cv::imwrite("a_bordes_output.jpg", resultado);
    std::cout << "-> Archivo generado: 'a_bordes_output.jpg'" << std::endl;
    return resultado;
}

//por cada pixel encendido, calculamos su curva
void ejecutarTransformadaHough(const cv::Mat& bordes) {
    int umbralVotos = 250; //a mayor, menos lineas rojas

    std::cout << "Iniciando Transformada de Hough (Lineas)..." << std::endl;
    int ancho = bordes.cols;
    int alto = bordes.rows;
    int diagMax = std::ceil(std::sqrt(ancho * ancho + alto * alto));
    cv::Mat acumulador = cv::Mat::zeros(diagMax * 2, 180, CV_32S);
    std::vector<float> cosTheta(180), sinTheta(180);

    for (int t = 0; t < 180; t++) { //Cache de angulos
        float rad = t * CV_PI / 180.0f;
        cosTheta[t] = std::cos(rad);
        sinTheta[t] = std::sin(rad);
    }
//El píxel vota por todos los ángulos posibles que lo cruzan
    for (int y = 0; y < alto; y++) { 
        for (int x = 0; x < ancho; x++) {
            if (bordes.at<uchar>(y, x) > 0) {
                for (int t = 0; t < 180; t++) {
                    int rho = std::round(x * cosTheta[t] + y * sinTheta[t]);//polar->parametrico
                    acumulador.at<int>(rho + diagMax, t)++;
                }
            }
        }
    }

    cv::Mat resultado;
    cv::cvtColor(bordes, resultado, cv::COLOR_GRAY2BGR);

    for (int rho = 1; rho < acumulador.rows - 1; rho++) {//buscamos los picos
        for (int theta = 1; theta < acumulador.cols - 1; theta++) {
            int votos = acumulador.at<int>(rho, theta);
            if (votos >= umbralVotos) { //si hay suficientes agregamos la linea
                bool esMaximoLocal = true;
                for (int dr = -1; dr <= 1; dr++) {
                    for (int dt = -1; dt <= 1; dt++) {
                        if (dr == 0 && dt == 0) continue;
                        if (acumulador.at<int>(rho + dr, theta + dt) >= votos) {
                            esMaximoLocal = false;
                        }
                    }
                }
                if (esMaximoLocal) {
                    float r = rho - diagMax;
                    float t = theta * CV_PI / 180.0f;
                    float a = std::cos(t);
                    float b = std::sin(t);
                    float x0 = a * r;
                    float y0 = b * r;
                    cv::Point pt1(cvRound(x0 + 1000 * (-b)), cvRound(y0 + 1000 * (a)));
                    cv::Point pt2(cvRound(x0 - 1000 * (-b)), cvRound(y0 - 1000 * (a)));
                    cv::line(resultado, pt1, pt2, cv::Scalar(0, 0, 255), 1, cv::LINE_AA);
                }
            }
        }
    }

    cv::imwrite("a_hough_output.jpg", resultado);
    std::cout << "-> Archivo generado: 'a_hough_output.jpg'" << std::endl;
}

int main() {
    std::string inputPath = "input.jpg";
    if (!fs::exists(inputPath)) {
        inputPath = "input.png";
        if (!fs::exists(inputPath)) {
            std::cout << "Error: No se encontro imagen de entrada." << std::endl;
            return -1;
        }
    }

    cv::Mat imgColor = cargarImagen(inputPath);
    if (imgColor.empty()) return -1;

    ejecutarDeteccionLineas(imgColor);

    cv::Mat mascaraBordes = ejecutarEncadenadoBordes(imgColor);

    ejecutarTransformadaHough(mascaraBordes);

    std::cout << "Procesamiento finalizado" << std::endl;
    return 0;
}
