document.getElementById("fileInput").addEventListener("change", function(){
    if(this.files.length > 0){
        alert("Image selected. Click Analyze Image.");
    }
});
