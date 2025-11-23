if(USING_3RD_PARTY)
    add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)
    find_package(Torch REQUIRED)
    set(CMAKE_PREFIX_PATH "${CMAKE_PREFIX_PATH};${CMAKE_SOURCE_DIR}/3rd-party/libtorch")
endif()

INCLUDE_DIRECTORIES("${CMAKE_SOURCE_DIR}/exam/common")

set(testlists
    "01_reducemean"
    "02_topk"
)

add_compile_options(-Wno-deprecated-builtins)

macro(MAKE_EXECUTABLE case_dir)
    set(case_name "contest_exam_${case_dir}")
    file(GLOB SRCS ${case_dir}/*.cpp ${case_dir}/*.su)

    foreach(item ${SRCS})
        set_source_files_properties(${item} PROPERTIES LANGUAGE SUPA)

        set_source_files_properties(${item} PROPERTIES COMPILE_FLAGS ${SUPA_CMAKE_FLAG})
    endforeach(item ${SRCS})

    add_executable(${case_name} ${SRCS})

    set_target_properties(${case_name} PROPERTIES LINKER_LANGUAGE SUPA)
    set_target_properties(${case_name} PROPERTIES LINK_FLAGS ${SUPA_CMAKE_LINK_FLAG})

    if(Torch_FOUND)
        target_link_libraries(${case_name} ${TORCH_LIBRARIES})
    endif()
endmacro(MAKE_EXECUTABLE case_dir)

foreach(item ${testlists})
    MAKE_EXECUTABLE(${item})
endforeach(item ${testlists})
