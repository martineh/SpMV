
#-------------------------------------------------------------
# Select the correct SIMD for your architecture
#-------------------------------------------------------------
#  SIMD Availables:
#      [*] AVX2
#      [*] RVV1_M2_256
#      [*] NEON
#      [*] SVE_128
#      [*] SVE_256
#
#-------------------------------------------------------------
SIMD=SVE_128
#-------------------------------------------------------------


#------------------------------------------------------------
# Enable Google Highway: 
#   [*] Enable:  Please, introduce the path to the library:
#                GO_HIGHWAY_HOME=<library_path>
#		 
#   [*] Disable: Leave the variable blank.
#                GO_HIGHWAY_HOME=                
#-------------------------------------------------------------
GO_HIGHWAY_HOME=/home/martineh/software/highway
# GO_HIGHWAY_HOME=
#-------------------------------------------------------------


#------------------------------------------------------------
# Enable ARMPL: 
#   [*] Enable:  Please, introduce the path to the library:
#                ARMPL_HOME=<library_path>
#		 
#   [*] Disable: Leave the variable blank.
#                ARMPL_HOME=                
#-------------------------------------------------------------
ARMPL_HOME=/home/martineh/software/arm-performance-libraries_26.01_deb/install/armpl_26.01_gcc/
# ARMPL_HOME=
#-------------------------------------------------------------
