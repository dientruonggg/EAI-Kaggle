set(fomo_model "${CMAKE_CURRENT_LIST_DIR}/../../../small_detectors/coco_eai_artifacts/fomo_pilot_int8.tflite")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${fomo_model}")
file(SHA256 "${fomo_model}" fomo_model_sha)
if(NOT fomo_model_sha STREQUAL "2ceceda0d35c8321283683fa01bb8c2ecc450479d3ae089d16e94e29faaca28e")
    message(FATAL_ERROR "Unexpected COCO-to-EAI INT8 FOMO model SHA-256: ${fomo_model_sha}")
endif()

idf_component_register(
    SRCS "main.cpp"
    PRIV_REQUIRES esp_driver_usb_serial_jtag esp_psram esp_rom esp_timer vfs
)
target_add_binary_data(${COMPONENT_LIB} "${fomo_model}" BINARY ALIGN 16)
target_compile_definitions(${COMPONENT_LIB} PRIVATE FOMO_MODEL_SHA="${fomo_model_sha}")

set(fomo100k_model "${CMAKE_CURRENT_LIST_DIR}/../../../fomo_100k/export-20261123-e61/fomo100k_int8.tflite")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${fomo100k_model}")
file(SHA256 "${fomo100k_model}" fomo100k_model_sha)
if(NOT fomo100k_model_sha STREQUAL "dace59d1f1ed08080ca514287d8c635b0af85828058aee49b242454ced2e099a")
    message(FATAL_ERROR "Unexpected trained FOMO 100k SHA-256: ${fomo100k_model_sha}")
endif()
target_add_binary_data(${COMPONENT_LIB} "${fomo100k_model}" BINARY ALIGN 16)
target_compile_definitions(${COMPONENT_LIB} PRIVATE FOMO100K_MODEL_SHA="${fomo100k_model_sha}" FOMO100K_SCORE_THRESHOLD=0.70F)

set(fomo200k_model "${CMAKE_CURRENT_LIST_DIR}/../../../fomo_200k/results-hyperparameters-20261123/long-winner/fomo200k_int8.tflite")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${fomo200k_model}")
file(SHA256 "${fomo200k_model}" fomo200k_model_sha)
if(NOT fomo200k_model_sha STREQUAL "269383c336e4fc38230d5e0b3b57eba7ec4200ca11cce182663bfe233749653a")
    message(FATAL_ERROR "Unexpected background-trained FOMO 196k SHA-256: ${fomo200k_model_sha}")
endif()
target_add_binary_data(${COMPONENT_LIB} "${fomo200k_model}" BINARY ALIGN 16)
target_compile_definitions(${COMPONENT_LIB} PRIVATE FOMO200K_MODEL_SHA="${fomo200k_model_sha}" FOMO200K_SCORE_THRESHOLD=0.70F)

set(bbox_model "${CMAKE_CURRENT_LIST_DIR}/../../../mobilenet_bbox05/export-20261121-ep16/mobilenet_bbox05_int8.tflite")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${bbox_model}")
file(SHA256 "${bbox_model}" bbox_model_sha)
if(NOT bbox_model_sha STREQUAL "afff2b4f766a2ec96ad5016175ea455f7fd42141f993b3a70ee5f143657b5f20")
    message(FATAL_ERROR "Unexpected trained bbox model SHA-256: ${bbox_model_sha}")
endif()
target_add_binary_data(${COMPONENT_LIB} "${bbox_model}" BINARY ALIGN 16 RENAME_TO mbv2_05_bbox_int8_tflite)
target_compile_definitions(${COMPONENT_LIB} PRIVATE BBOX_MODEL_SHA="${bbox_model_sha}" BBOX_SCORE_THRESHOLD=0.60F)

set(dtnet_model "${CMAKE_CURRENT_LIST_DIR}/../../../../artifacts/release_frozen/weights/dtnet_nwd_tal_full6k_int8.tflite")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${dtnet_model}")
file(SHA256 "${dtnet_model}" dtnet_model_sha)
if(NOT dtnet_model_sha STREQUAL "e09e29a9a508313bae4b902590084da1abf0dff5312deaa400ef6b8e2725fbde")
    message(FATAL_ERROR "Unexpected frozen DTNet SHA-256: ${dtnet_model_sha}")
endif()
# ESP32-S3 ROM inflates DTNet into PSRAM on first selection.
set(dtnet_compressed "${CMAKE_CURRENT_BINARY_DIR}/dtnet_model.zlib")
execute_process(COMMAND "${PYTHON}" -c
    "import pathlib,sys,zlib; pathlib.Path(sys.argv[2]).write_bytes(zlib.compress(pathlib.Path(sys.argv[1]).read_bytes(), 9))"
    "${dtnet_model}" "${dtnet_compressed}" COMMAND_ERROR_IS_FATAL ANY)
file(SIZE "${dtnet_model}" dtnet_model_bytes)
target_add_binary_data(${COMPONENT_LIB} "${dtnet_compressed}" BINARY ALIGN 16)
target_compile_definitions(${COMPONENT_LIB} PRIVATE DTNET_MODEL_SHA="${dtnet_model_sha}" DTNET_MODEL_BYTES=${dtnet_model_bytes})
