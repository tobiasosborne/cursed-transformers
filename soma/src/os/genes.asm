; Pack the nine models into a host or boot image. make os-boot-test uses
; the trained genes in results/. Tests can point OS_GENE_DIR at small genes.

%ifdef OS_GENE_DIR
    %strcat OS_FS_GENE OS_GENE_DIR, "filesystem.gene"
%else
    %define OS_GENE_DIR "results/m2/"
    %define OS_FS_GENE "results/m1/fs-D64-L3-H4-s1.gene"
%endif

section .data

align 8
os_models:
    dq gene_dispatcher, gene_scheduler, gene_process, gene_memory, gene_cache
    dq gene_filesystem, gene_driver, gene_loader, gene_frame

%macro os_gene 1
    align 8
gene_%1:
    %defstr %%file %1
    %strcat %%path OS_GENE_DIR, %%file, ".gene"
    incbin %%path
%endmacro

os_gene dispatcher
os_gene scheduler
os_gene process
os_gene memory
os_gene cache
align 8
gene_filesystem: incbin OS_FS_GENE
os_gene driver
os_gene loader
os_gene frame
